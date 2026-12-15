"""
Training, evaluation and embedding extraction for ConvVAE / SparseConvVAE / conditional ConvVAE (CVAE).

Loss convention: per-sample SUM of squared errors (off-diagonal only) + beta * KL,
so beta = 2 * sigma^2 of a Gaussian decoder.

Batches are (x, y) or (x, y, cond) with x = (exams, windows, bands, C, C). A conditional model
(model.cond_dim > 0) needs a dataset built with return_cond=True; all windows of an exam share its cond.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from torch.utils.tensorboard import SummaryWriter
import kmapper as km
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
import umap

from . import config as c
from .viz import heatmap_bands, compare_heatmaps_model
from .train_utils import FoldR2, mean_offdiag_per_band, unpack_batch
import warnings



# ======================================================================================
# 1. Initialisation
# ======================================================================================
def init_model(model, loader, n_batches=None):
    """Xavier/He weights, output bias at the typical value of each band (needs the training loader)."""
    model.reset_parameters()
    model.set_output_bias(mean_offdiag_per_band(loader, n_batches, offdiag=model.mask_diag))
    return model


# ======================================================================================
# 2. Loss, beta schedule, optimiser
# ======================================================================================
def _offdiag(x):
    mask = ~torch.eye(x.shape[-1], dtype=torch.bool, device=c.device)
    return x[..., mask]


def _kl_per_sample(model, posterior):
    if hasattr(model, "kl_per_sample"):
        return model.kl_per_sample(*posterior)
    mu, log_var = posterior
    return -0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).sum(-1)


def loss_function(model, x_reconstructed, x, posterior, beta):
    n = x.shape[0]
    recon = F.mse_loss(_offdiag(x_reconstructed), _offdiag(x), reduction="sum") / n  # off-diag SSE per sample
    kld = _kl_per_sample(model, posterior).mean()  # nats per sample
    return recon + beta * kld, recon, kld


def beta_at(epoch, beta_max, anneal_start, anneal_epochs):
    """0 before anneal_start, linear ramp over anneal_epochs, then beta_max."""
    if anneal_epochs <= 0:
        return beta_max
    t = (epoch - anneal_start) / anneal_epochs
    return beta_max * min(max(t, 0.0), 1.0)


def make_optimizer(model, lr=1e-3, weight_decay=1e-5):
    """AdamW; weight decay only on conv/linear weights, not on biases, norm layers or latent heads."""
    head_modules = [model.fc_mu, model.fc_logvar]
    if getattr(model, "fc_gamma", None) is not None:
        head_modules.append(model.fc_gamma)
    heads = {id(p) for m in head_modules for p in m.parameters()}

    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim > 1 and id(p) not in heads else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=lr)


# ======================================================================================
# 3. Train / evaluate
# ======================================================================================
def train_one_epoch(model, loader, optimizer, device, beta):
    model.train()
    tot = rec = kl = 0.0
    n = 0
    for batch in loader:
        x, cond = unpack_batch(batch, device, model.cond_dim)
        x_rec, *posterior = model(x, cond)
        loss, r, k = loss_function(model, x_rec, x, posterior, beta)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        bs = x.shape[0]
        tot += loss.item() * bs
        rec += r.item() * bs
        kl += k.item() * bs
        n += bs
    return tot / n, rec / n, kl / n


@torch.no_grad()
def evaluate(model, loader, device, beta, offdiag_r2=True):
    """Deterministic (z = mu, or gated mu for SparseConvVAE). Accumulated over the whole loader."""
    model.eval()
    n, numel, sse_all, kl_sum = 0, 0, 0.0, 0.0
    r2 = FoldR2(offdiag=offdiag_r2)
    for batch in loader:
        x, cond = unpack_batch(batch, device, model.cond_dim)
        x_rec, *posterior = model(x, cond)
        x_off, rec_off = _offdiag(x), _offdiag(x_rec)
        n += x.shape[0]
        numel += x_off.numel()
        sse_all += F.mse_loss(rec_off, x_off, reduction="sum").item()
        kl_sum += _kl_per_sample(model, posterior).sum().item()
        r2.update(x, x_rec)
    recon, mse, kld = sse_all / n, sse_all / numel, kl_sum / n
    return {"total": recon + beta * kld, "recon": recon, "mse": mse, "kld": kld, "r2": r2.compute()}


def fit(model, trainloader, valloader,
        epochs=150, lr=1e-3, weight_decay=1e-5,
        beta_max=5e-4, anneal_start=50, anneal_epochs=50, use_plateau=True,
        ckpt_path="best_vae.pt", device=c.device,
        log_dir=None, plot_every=50):

    if log_dir is None:
        log_dir = Path(ckpt_path).parent / "tb"
    writer = SummaryWriter(log_dir=str(log_dir))

    optimizer = make_optimizer(model, lr, weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
                 if use_plateau else None)
    anneal_end = anneal_start + anneal_epochs
    if epochs <= anneal_end:
        print(f"warning: epochs ({epochs}) <= end of annealing ({anneal_end}); "
              f"no best checkpoint will be saved, the last epoch is kept")

    keys = ["beta", "train_total", "train_recon", "train_kld",
            "val_total", "val_recon", "val_mse", "val_kld", "val_r2"]
    history = {k: [] for k in keys}
    best_val, best_state = float("inf"), None

    try:
        for epoch in range(epochs):
            step = epoch + 1
            beta = beta_at(epoch, beta_max, anneal_start, anneal_epochs)
            tr = train_one_epoch(model, trainloader, optimizer, device, beta)
            va = evaluate(model, valloader, device, beta)

            for k, v in zip(keys, (beta, *tr, va["total"], va["recon"], va["mse"], va["kld"], va["r2"])):
                history[k].append(v)

            # Logowanie na żywo do TensorBoard
            writer.add_scalars("Loss/Total", {"train": tr[0], "val": va["total"]}, step)
            writer.add_scalars("Loss/Recon_SSE", {"train": tr[1], "val": va["recon"]}, step)
            writer.add_scalars("Loss/KLD", {"train": tr[2], "val": va["kld"]}, step)
            writer.add_scalar("Metrics/val_MSE", va["mse"], step)
            writer.add_scalar("Metrics/val_R2", va["r2"], step)
            writer.add_scalar("Hyperparams/beta", beta, step)
            writer.add_scalar("Hyperparams/lr", optimizer.param_groups[0]["lr"], step)

            if epoch >= anneal_end:
                if va["total"] < best_val:
                    best_val = va["total"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    torch.save(best_state, ckpt_path)
                if scheduler is not None:
                    scheduler.step(va["total"])

            # Okresowy podgląd rekonstrukcji i aktywnych wymiarów latent w TensorBoard
            if plot_every and (step == 1 or step % plot_every == 0):
                figs = plot_reconstructions(model, valloader, exam_idx=0, window_indices=(10, 70, 120), device=device, show=False)
                for idx, fig in enumerate(figs):
                    writer.add_figure(f"Reconstructions/window_{idx}", fig, global_step=step)
                    plt.close(fig)

                val_mu, _, _ = encode_bags(model, valloader, device=device)
                active_dims = int((np.var(val_mu, axis=(0, 1)) > 0.01).sum())
                writer.add_scalar("Latent/active_dims", active_dims, step)

            writer.flush()

            print(f"epoch {step:3d}/{epochs}  beta {beta:.2e}  "
                  f"train {tr[0]:.4f}  val {va['total']:.4f}  "
                  f"recon {va['recon']:.4f}  MSE {va['mse']:.5f}  "
                  f"KL {va['kld']:.2f}  R2 {va['r2']:.3f}")
    finally:
        writer.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


# ======================================================================================
# 4. Plots and embeddings for the MIL step
# ======================================================================================
def plot_history(history, skip=1):
    h = {k: np.asarray(v)[skip:] for k, v in history.items()}
    ep = np.arange(skip, skip + len(h["beta"]))
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)

    ax[0, 0].plot(ep, h["train_total"], label="loss (train)")
    ax[0, 0].plot(ep, h["val_total"], label="loss (val)")
    ax[0, 0].set_title("beta-weighted loss: recon + beta*KL")

    ax[0, 1].plot(ep, h["train_recon"], label="reconstruction (train)")
    ax[0, 1].plot(ep, h["val_recon"], label="reconstruction (val)")
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_title("reconstruction (off-diag SSE per sample)")

    ax[1, 0].plot(ep, h["train_kld"], label="KL (train)")
    ax[1, 0].plot(ep, h["val_kld"], label="KL (val)")
    ax[1, 0].set_title("KL divergence (nats per window)")
    twin = ax[1, 0].twinx()
    twin.plot(ep, h["beta"], "k:", label="beta")
    twin.set_ylabel("beta")

    ax[1, 1].plot(ep, h["val_r2"], label="R2 (val)")
    ax[1, 1].set_title("R2 vs. predicting the mean matrix")

    for a in ax.ravel():
        a.set_xlabel("epoch")
        if a is not ax[1, 0]:
            a.legend()

    lines = ax[1, 0].get_lines() + twin.get_lines()
    ax[1, 0].legend(lines, [l.get_label() for l in lines])

    fig.tight_layout()
    return fig


@torch.no_grad()
def encode_bags(model, loader, device=c.device):
    """Posterior means/log-vars per window, shaped (exams, windows, latent), plus exam labels.
    Needs the same number of windows in every bag (e.g. 150) so batches can be concatenated.
    For a conditional model the loader must also return the condition (return_cond=True).
    For SparseConvVAE, use encode_bags_sparse (for diagnostics) or embed_bags (for gated MIL features)."""
    model.eval()
    mus, logvars, ys = [], [], []
    for batch in loader:
        e, w = batch[0].shape[:2]
        x, cond = unpack_batch(batch, device, model.cond_dim)
        post = model.encode(x, cond)
        mu, log_var = post[0], post[1]
        mus.append(mu.view(e, w, -1).cpu())
        logvars.append(log_var.view(e, w, -1).cpu())
        ys.append(torch.as_tensor(batch[1]))
    return torch.cat(mus).numpy(), torch.cat(logvars).numpy(), torch.cat(ys).numpy()


@torch.no_grad()
def encode_bags_sparse(model, loader, device=c.device):
    """Gated sparse codes z and gate probabilities gamma, shaped (exams, windows, latent), plus exam labels."""
    model.eval()
    zs, gammas, ys = [], [], []
    for batch in loader:
        e, w = batch[0].shape[:2]
        x, cond = unpack_batch(batch, device, model.cond_dim)
        mu, _, gamma = model.encode(x, cond)
        z = model.code(mu, gamma)
        zs.append(z.view(e, w, -1).cpu())
        gammas.append(gamma.view(e, w, -1).cpu())
        ys.append(torch.as_tensor(batch[1]))
    return torch.cat(zs).numpy(), torch.cat(gammas).numpy(), torch.cat(ys).numpy()


@torch.no_grad()
def embed_bags(model, loader, device=c.device):
    """Deterministic embeddings per window for downstream MIL: (exams, windows, latent), plus exam labels.
    Returns mu for ConvVAE and exact-zero gated mu for SparseConvVAE."""
    model.eval()
    zs, ys = [], []
    for batch in loader:
        e, w = batch[0].shape[:2]
        x, cond = unpack_batch(batch, device, model.cond_dim)
        z = model.embed(x, cond) if hasattr(model, "embed") else model.encode(x, cond)[0]
        zs.append(z.view(e, w, -1).cpu())
        ys.append(torch.as_tensor(batch[1]))
    return torch.cat(zs).numpy(), torch.cat(ys).numpy()


@torch.no_grad()
def plot_reconstructions(model, loader, exam_idx=0, window_indices=(0, 1, 2), device=c.device, show=True):
    """Original vs reconstruction vs squared error using viz.compare_heatmaps_model."""
    model.eval()
    batch = next(iter(loader))
    single_batch = [torch.as_tensor(b)[exam_idx : exam_idx + 1] for b in batch]
    x, cond = unpack_batch(single_batch, device, model.cond_dim)
    x_rec, *_ = model(x, cond)

    x_5d = x.unsqueeze(0)
    rec_5d = x_rec.unsqueeze(0)

    figs = []
    for wi in window_indices:
        res = compare_heatmaps_model(x_5d, rec_5d, recon_i=0, window_i=wi)
        fig = res if isinstance(res, plt.Figure) else plt.gcf()
        figs.append(fig)
        if show:
            plt.show()
    return figs


def plot_tsne(val_mu, val_y, title="t-SNE of Latent Space", random_state=0, show=True):
    """t-SNE of all validation window embeddings (3D uniform bags or 2D pre-flattened windows)."""
    if val_mu.ndim == 3:
        _, n_windows, latent_dim = val_mu.shape
        z_flat = val_mu.reshape(-1, latent_dim)
        instance_labels = np.repeat(val_y, n_windows)
    else:
        z_flat = val_mu
        instance_labels = val_y

    z_tsne = TSNE(n_components=2, init="pca", learning_rate="auto", random_state=random_state).fit_transform(z_flat)

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(z_tsne[:, 0], z_tsne[:, 1], c=instance_labels, cmap="coolwarm", s=5)
    fig.colorbar(sc, ax=ax)
    ax.set(title=title, xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2")
    if show:
        plt.show()
    return fig

def draw_mapper_on_ax(ax, projected, graph, labels, title):
    """Rysuje rzutowanie 2D oraz węzły i krawędzie grafu KeplerMapper na podanej osi matplotlib."""
    sc = ax.scatter(projected[:, 0], projected[:, 1], c=labels, cmap="coolwarm", s=5, alpha=0.35)

    node_centers = {}
    node_colors = []
    node_sizes = []
    for node_id, member_idx in graph["nodes"].items():
        node_centers[node_id] = projected[member_idx].mean(axis=0)
        node_colors.append(np.mean(labels[member_idx]))
        node_sizes.append(25 + 3 * len(member_idx))

    for src, targets in graph["links"].items():
        p1 = node_centers[src]
        for dst in targets:
            p2 = node_centers[dst]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", alpha=0.25, linewidth=0.8)

    if node_centers:
        coords = np.array(list(node_centers.values()))
        ax.scatter(
            coords[:, 0], coords[:, 1],
            c=node_colors, cmap="coolwarm", vmin=0, vmax=1,
            s=node_sizes, edgecolors="black", linewidths=0.8, zorder=5)

    n_nodes = len(graph["nodes"])
    n_edges = sum(len(v) for v in graph["links"].values())
    ax.set(
        title=f"{title}\n(nodes={n_nodes}, edges={n_edges})",
        xlabel="Lens dimension 1 (UMAP 1)",
        ylabel="Lens dimension 2 (UMAP 2)")
    return sc


def plot_kepler_mapper(val_mu, val_y,
                       color_values=None,
                       color_label="Exam Label",
                       out_html_path="kepler_mapper.html",
                       out_png_path=None,
                       out_nodes_path=None,
                       out_viewer_data_path=None,
                       custom_tooltips=None,
                       tooltip_builder=None,
                       title="KeplerMapper of Latent Space",
                       n_cubes=10,
                       perc_overlap=0.35,
                       eps=0.5,
                       min_samples=5,
                       random_state=0,
                       panel_ax=None,
                       panel_title=None,
                       show=True):
    if val_mu.ndim == 3:
        _, n_windows, latent_dim = val_mu.shape
        z_flat = val_mu.reshape(-1, latent_dim)
        instance_labels = np.repeat(val_y, n_windows)
    else:
        z_flat = val_mu
        instance_labels = val_y

    node_color_vals = np.asarray(color_values) if color_values is not None else instance_labels

    mapper = km.KeplerMapper(verbose=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="n_jobs value 1 overridden to 1 by setting random_state")
        projected = mapper.fit_transform(
            z_flat,
            projection=[umap.UMAP(n_components=2, metric="cosine", random_state=random_state)],
            scaler=None,
        )

    graph = mapper.map(
        projected, z_flat,
        cover=km.Cover(n_cubes=n_cubes, perc_overlap=perc_overlap),
        clusterer=DBSCAN(eps=eps, min_samples=min_samples, metric="cosine"),
    )

    if out_viewer_data_path is not None:
        Path(out_viewer_data_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "nodes": dict(graph["nodes"]),
            "links": {k: list(v) for k, v in graph["links"].items()},
            "projected": projected,
            "color_values": node_color_vals,
            "color_label": color_label,
            "title": title,
        }, out_viewer_data_path)

    if tooltip_builder is not None:
        custom_tooltips = tooltip_builder(graph)

    if out_html_path is not None:
        mapper.visualize(
            graph,
            path_html=str(out_html_path),
            title=title,
            color_values=node_color_vals,
            color_function_name=color_label,
            custom_tooltips=custom_tooltips,
        )

    if out_nodes_path is not None:
        Path(out_nodes_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(graph["nodes"], out_nodes_path)

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = draw_mapper_on_ax(ax, projected, graph, node_color_vals, title)
    fig.colorbar(sc, ax=ax, label=color_label)

    if out_png_path is not None:
        Path(out_png_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    if panel_ax is not None:
        panel_sc = draw_mapper_on_ax(panel_ax, projected, graph, node_color_vals, panel_title or title)
        return fig, panel_sc
    return fig


@torch.no_grad()
def plot_prior_samples(model, num_samples=7, cond=None, device=c.device, show=True):
    """Sample from the prior (N(0, I), or spike-and-slab alpha * N(0, I) for SparseConvVAE) and decode."""
    model.eval()
    z = torch.randn((num_samples, model.latent), device=device)
    if getattr(model, "sparse", False):
        z = z * (torch.rand_like(z) < model.alpha).to(z.dtype)
    generated = model.decode(z, cond=cond)

    figs = []
    for i in range(num_samples):
        res = heatmap_bands(generated[i], input_type="reconstructed", title=f"Prior sample {i}")
        fig = res if isinstance(res, plt.Figure) else plt.gcf()
        figs.append(fig)
        if show:
            plt.show()
    return figs

#helpers
def save_fig(fig, path, dpi=150):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)