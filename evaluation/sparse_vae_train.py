import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import deep_models.config as c
from deep_models.data import load_folds, make_splits, S00MILDataset
from deep_models.vae import SparseConvVAE, plot_latent_usage
from deep_models.vae_train import (
    init_model,
    fit,
    plot_history,
    encode_bags,
    encode_bags_sparse,
    embed_bags,
    plot_reconstructions,
    plot_tsne,
    plot_prior_samples,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train SparseConvVAE / Sparse Conditional ConvVAE")
    parser.add_argument("--split", type=int, default=7, help="Split (fold) index")
    parser.add_argument("--run", type=int, default=1, help="Run index")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-instances", type=int, default=150)
    parser.add_argument("--latent", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.1, help="Prior spike-and-slab inclusion probability")
    parser.add_argument("--temp", type=float, default=0.5, help="Concrete / Gumbel-Softmax temperature")
    parser.add_argument("--cond-dim", type=int, default=0, help="Conditioning vector dim (0 = unconditional SparseVAE, 2 = SparseCVAE)")
    parser.add_argument("--no-cond-encoder", action="store_true", help="Do not pass cond to encoder (decoder only)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--beta-max", type=float, default=5e-4)
    parser.add_argument("--anneal-start", type=int, default=50)
    parser.add_argument("--anneal-epochs", type=int, default=50)
    parser.add_argument("--no-plateau", action="store_true", help="Disable ReduceLROnPlateau scheduler")
    parser.add_argument("--plot-every", type=int, default=50, help="Log images to TensorBoard every N epochs (0 = disable)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 recommended on NFS)")
    parser.add_argument("--out-dir", type=str, default=None, help="Base output dir (defaults to runs/sparse_vae or runs/sparse_cvae)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def save_fig(fig, path: Path, dpi: int = 150):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def get_best_epoch_info(history: dict, anneal_end: int) -> dict:
    """Find the 1-indexed epoch where the best checkpoint was saved after annealing."""
    val_totals = np.asarray(history["val_total"])
    if len(val_totals) <= anneal_end:
        best_idx = len(val_totals) - 1
    else:
        post_anneal = val_totals[anneal_end:]
        best_idx = anneal_end + int(np.argmin(post_anneal))

    return {
        "best_epoch": int(best_idx + 1),
        "best_val_total": float(history["val_total"][best_idx]),
        "best_val_recon": float(history["val_recon"][best_idx]),
        "best_val_mse": float(history["val_mse"][best_idx]),
        "best_val_kld": float(history["val_kld"][best_idx]),
        "best_val_r2": float(history["val_r2"][best_idx]),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    use_cond = args.cond_dim > 0
    cond_in_encoder = not args.no_cond_encoder
    base_dir = Path(args.out_dir) if args.out_dir else Path("runs/sparse_cvae" if use_cond else "runs/sparse_vae")

    cond_tag = f"_cond{args.cond_dim}" if use_cond else ""
    run_name = f"split{args.split}_run{args.run}_epochs{args.epochs}_a{args.alpha}{cond_tag}"
    run_dir = base_dir / run_name
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[INFO] Starting SparseConvVAE experiment: {run_dir} "
        f"(alpha={args.alpha}, temp={args.temp}, cond_dim={args.cond_dim}, cond_in_encoder={cond_in_encoder})",
        flush=True,
    )
    print(f"[INFO] Live monitoring: tensorboard --logdir {base_dir}", flush=True)

    developmental_folds = load_folds(c.dev_path)
    _, train_idx, val_idx, test_idx = next(split for split in make_splits(developmental_folds) if split[0] == args.split)

    train_ds = S00MILDataset(train_idx, max_instances=args.max_instances, train=True, return_cond=use_cond)
    val_ds = S00MILDataset(val_idx, max_instances=args.max_instances, train=False, return_cond=use_cond)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    ckpt_path = run_dir / f"best_vae_split{args.split}.pt"
    model = SparseConvVAE(
        latent=args.latent,
        alpha=args.alpha,
        temp=args.temp,
        cond_dim=args.cond_dim,
        cond_in_encoder=cond_in_encoder,
    ).to(c.device)
    init_model(model, train_loader)

    history = fit(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        beta_max=args.beta_max,
        anneal_start=args.anneal_start,
        anneal_epochs=args.anneal_epochs,
        use_plateau=not args.no_plateau,
        ckpt_path=str(ckpt_path),
        device=c.device,
        log_dir=str(run_dir / "tb"),
        plot_every=args.plot_every,
    )
    torch.save(history, run_dir / "history.pt")

    anneal_end = args.anneal_start + args.anneal_epochs
    best_info = get_best_epoch_info(history, anneal_end)
    print(
        f"\n[BEST CHECKPOINT] Epoch: {best_info['best_epoch']}/{args.epochs} | "
        f"val_total: {best_info['best_val_total']:.4f} | "
        f"val_recon: {best_info['best_val_recon']:.4f} | "
        f"val_MSE: {best_info['best_val_mse']:.5f} | "
        f"val_KLD: {best_info['best_val_kld']:.2f} | "
        f"val_R2: {best_info['best_val_r2']:.3f}\n",
        flush=True,
    )

    summary_payload = {**vars(args), "model_type": "SparseConvVAE", "cond_in_encoder": cond_in_encoder, **best_info}
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary_payload, f, indent=2)

    print("[INFO] Generating final plots...", flush=True)
    fig_hist = plot_history(history, skip=1)
    save_fig(fig_hist, plots_dir / "01_history.png")

    best_model = SparseConvVAE(
        latent=args.latent,
        alpha=args.alpha,
        temp=args.temp,
        cond_dim=args.cond_dim,
        cond_in_encoder=cond_in_encoder,
    ).to(c.device)
    state_dict = torch.load(ckpt_path, map_location=c.device, weights_only=True)
    best_model.load_state_dict(state_dict)
    best_model.eval()

    val_mu, val_logvar, val_y = encode_bags(best_model, val_loader, device=c.device)
    val_z_sample, val_gamma, _ = encode_bags_sparse(best_model, val_loader, device=c.device)
    val_z_gated, _ = embed_bags(best_model, val_loader, device=c.device)  # deterministic gated mu for MIL
    np.savez(
        run_dir / "val_embeddings.npz",
        mu=val_mu,
        logvar=val_logvar,
        gamma=val_gamma,
        z_sample=val_z_sample,
        z=val_z_gated,
        y=val_y,
    )

    fig_lat, order, n_active = plot_latent_usage(val_mu, val_logvar, thr=0.01)
    save_fig(fig_lat, plots_dir / f"02_latent_usage_active{n_active}.png")

    # Mean gate activation gamma per latent dimension across validation windows
    mean_gamma = val_gamma.mean(axis=(0, 1))
    n_open_gates = int((mean_gamma > 0.1).sum())
    fig_g, ax_g = plt.subplots(figsize=(10, 3.5))
    ax_g.bar(np.arange(args.latent), mean_gamma[order])
    ax_g.axhline(args.alpha, color="r", linestyle="--", label=f"prior alpha={args.alpha}")
    ax_g.set(title=f"Mean gate probability gamma (open > 0.1: {n_open_gates}/{args.latent})", xlabel="Latent unit (sorted)", ylabel="Mean gamma")
    ax_g.legend()
    save_fig(fig_g, plots_dir / f"02b_gate_usage_open{n_open_gates}.png")

    win_indices = (10, 70, 120)
    rec_figs = plot_reconstructions(best_model, val_loader, exam_idx=0, window_indices=win_indices, device=c.device, show=False)
    for wi, fig in zip(win_indices, rec_figs):
        save_fig(fig, plots_dir / f"03_reconstruction_win{wi}.png")

    fig_tsne = plot_tsne(val_z_gated, val_y, title="t-SNE of Gated Sparse Latent Space", show=False)
    save_fig(fig_tsne, plots_dir / "04_tsne.png")

    num_prior = 3
    sample_cond = None
    if use_cond:
        first_batch = next(iter(val_loader))
        sample_cond = torch.as_tensor(first_batch[2][:num_prior], dtype=torch.float32, device=c.device)

    prior_figs = plot_prior_samples(best_model, num_samples=num_prior, cond=sample_cond, device=c.device, show=False)
    for idx, fig in enumerate(prior_figs):
        save_fig(fig, plots_dir / f"05_prior_sample_{idx}.png")

    print(
        f"[INFO] Finished! Best epoch: {best_info['best_epoch']}/{args.epochs} | "
        f"Active units: {n_active}/{args.latent} | Open gates (>0.1): {n_open_gates}/{args.latent} | "
        f"Saved in: {run_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()

#python -u sparse_vae_train.py --split 7 --epochs 600 --alpha 0.1 --cond-dim 0 #svae
#python -u sparse_vae_train.py --split 7 --epochs 600 --alpha 0.1 --cond-dim 2 #scvae