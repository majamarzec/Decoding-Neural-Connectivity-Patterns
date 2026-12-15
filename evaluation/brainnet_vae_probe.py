import argparse
import gc
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

import deep_models.config as c
from deep_models.data import S00MILDataset, load_folds, make_splits
from deep_models.vae_bncnn import BrainNetCNNVAE
from deep_models.vae_train import init_model, plot_kepler_mapper, save_fig
from evaluation import (
    active_mask,
    extract_raw_from_loader,
    flatten_offdiag_bags,
    get_device,
    pca_bags,
    plot_embedding_votes,
    run_nn_probes,
    select_dims,
)
from evaluation.encoders import embed_raw_bags
from extract_features.lib import load_s00_conn_memmap


def log(msg, t0=None):
    """Print an unbuffered status message with optional elapsed time."""
    if t0 is not None:
        print(f"[INFO] {msg} ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        print(f"[INFO] {msg}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation of BrainNetCNNVAE / BrainNetCVAE representations and MIL probes")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to training experiment folder")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional path to a specific .pt checkpoint file")
    parser.add_argument("--split", type=int, default=None, help="Split index (if omitted, read from summary.json)")
    parser.add_argument("--latent", type=int, default=None, help="Latent dimensionality (if omitted, read from summary.json)")
    parser.add_argument("--cond-dim", type=int, default=None, help="Conditioning dimensionality (if omitted, read from summary.json)")
    parser.add_argument("--max-instances", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--active-thr", type=float, default=0.01, help="Variance threshold for active_mask")
    parser.add_argument("--kmapper-cubes", type=int, default=10, help="Number of cover cubes for KeplerMapper")
    parser.add_argument("--kmapper-overlap", type=float, default=0.35, help="Cube overlap fraction (0..1)")
    parser.add_argument("--kmapper-eps", type=float, default=0.5, help="DBSCAN epsilon radius (cosine metric)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    t_start = time.perf_counter()
    args = parse_args()
    device = get_device()
    run_dir = Path(args.run_dir)

    cfg_path = run_dir / "summary.json"
    saved_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    split_k = args.split if args.split is not None else saved_cfg.get("split", 7)
    latent_dim = args.latent if args.latent is not None else saved_cfg.get("latent", 64)
    e2e_ch = tuple(saved_cfg.get("e2e_ch", (32, 32)))
    e2n_ch = saved_cfg.get("e2n_ch", 64)
    n2g_ch = saved_cfg.get("n2g_ch", 256)
    batchnorm = saved_cfg.get("batchnorm", False)
    cond_dim = args.cond_dim if args.cond_dim is not None else saved_cfg.get("cond_dim", 0)
    cond_in_encoder = saved_cfg.get("cond_in_encoder", True)
    ckpt_path = Path(args.ckpt) if args.ckpt else run_dir / f"best_vae_split{split_k}.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    use_cond = cond_dim > 0
    model_label = "BrainNetCVAE" if use_cond else "BrainNetVAE"
    log(
        f"Evaluating {model_label} model: {ckpt_path} "
        f"(split={split_k}, latent={latent_dim}, e2e={e2e_ch}, cond_dim={cond_dim}, device={device})"
    )

    def make_model():
        return BrainNetCNNVAE(
            latent=latent_dim,
            e2e_ch=e2e_ch,
            e2n_ch=e2n_ch,
            n2g_ch=n2g_ch,
            batchnorm=batchnorm,
            cond_dim=cond_dim,
            cond_in_encoder=cond_in_encoder,
        ).to(device)

    # 1. Load dataset splits
    t0 = time.perf_counter()
    log("Loading fold definitions and building dataloaders...")
    developmental_folds = load_folds(c.dev_path)
    _, train_idx, val_idx, test_idx = next(split for split in make_splits(developmental_folds) if split[0] == split_k)
    log(f"Split {split_k} sizes: train={len(train_idx)}  val={len(val_idx)}  test={len(test_idx)}")

    trainset = S00MILDataset(train_idx, max_instances=args.max_instances, train=False, return_cond=use_cond)
    valset = S00MILDataset(val_idx, max_instances=args.max_instances, train=False, return_cond=use_cond)
    testset = S00MILDataset(test_idx, max_instances=args.max_instances, train=False, return_cond=use_cond)

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    trainloader = DataLoader(trainset, shuffle=False, **loader_kw)
    valloader = DataLoader(valset, shuffle=False, **loader_kw)
    testloader = DataLoader(testset, shuffle=False, **loader_kw)
    log("Dataloaders initialized", t0)

    # 2. Extract raw features & build representations
    t0 = time.perf_counter()
    log("Extracting raw connectivity bags from dataloaders...")
    if use_cond:
        raw_tr, y_train, cond_tr = extract_raw_from_loader(trainloader)
        raw_va, y_val, cond_va = extract_raw_from_loader(valloader)
        raw_te, y_test, cond_te = extract_raw_from_loader(testloader)
    else:
        raw_tr, y_train = extract_raw_from_loader(trainloader)
        raw_va, y_val = extract_raw_from_loader(valloader)
        raw_te, y_test = extract_raw_from_loader(testloader)
        cond_tr = cond_va = cond_te = None

    raw_splits = {"train": raw_tr, "val": raw_va, "test": raw_te}
    cond_splits = {"train": cond_tr, "val": cond_va, "test": cond_te}
    log("Raw bags extracted", t0)

    t0 = time.perf_counter()
    log("Computing raw_offdiag and PCA representations...")
    bags = {"raw_offdiag": {s: flatten_offdiag_bags(raw_splits[s]) for s in ("train", "val", "test")}}
    bags["pca"] = pca_bags(bags["raw_offdiag"], n_components=latent_dim, seed=args.seed)
    log("Baseline features (raw_offdiag, PCA) ready", t0)

    # Untrained model (random baseline)
    t0 = time.perf_counter()
    log(f"Encoding bags with untrained (random) {model_label}...")
    torch.manual_seed(args.seed)
    vae_rand = make_model()
    init_model(vae_rand, trainloader)
    vae_rand.eval()
    bags["vae_random_mu"] = {
        s: embed_raw_bags(vae_rand, raw_splits[s], cond_bags=cond_splits[s], device=device, stack=False)
        for s in ("train", "val", "test")
    }
    log("Untrained encoding complete", t0)

    # Trained model
    t0 = time.perf_counter()
    log(f"Encoding bags with trained {model_label}...")
    torch.manual_seed(args.seed)
    vae_trained = make_model()
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    vae_trained.load_state_dict(state_dict)
    vae_trained.eval()
    bags["vae_trained_mu"] = {
        s: embed_raw_bags(vae_trained, raw_splits[s], cond_bags=cond_splits[s], device=device, stack=False)
        for s in ("train", "val", "test")
    }

    mask = active_mask(bags["vae_trained_mu"]["train"], thr=args.active_thr)
    n_active = int(mask.sum())
    log(f"Trained active units on train (thr={args.active_thr}): {n_active} / {latent_dim}", t0)
    bags["vae_trained_mu_active"] = select_dims(bags["vae_trained_mu"], mask)

    representations = ["raw_offdiag", "pca", "vae_random_mu", "vae_trained_mu", "vae_trained_mu_active"]

    # 3. MIL probes (ABMIL_linear, ABMIL_h64, linear probes)
    t0 = time.perf_counter()
    log("Running MIL probes across all representations...")
    rows, artifacts = run_nn_probes(
        bags=bags,
        representations=representations,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        return_artifacts=True,
        abmil_variants={"ABMIL_linear": None, "ABMIL_h64": 64},
    )
    log("MIL probes finished", t0)

    df = pd.DataFrame(rows)
    df.to_csv(eval_dir / "mil_probes_results.csv", index=False)
    with open(eval_dir / "mil_probes_results.md", "w") as f:
        f.write(df.to_markdown(index=False))

    print("\n=== MIL PROBE RESULTS ===", flush=True)
    print(df.to_string(index=False), flush=True)
    print("=========================\n", flush=True)

    # Save active unit mask and trained probe artifacts
    log("Saving active_mask.npy and mil_artifacts.pt...")
    np.save(eval_dir / "active_mask.npy", mask)
    torch.save(artifacts, eval_dir / "mil_artifacts.pt")

    # 4. t-SNE visualizations (prob and vote)
    t0 = time.perf_counter()
    log("Computing t-SNE projections...")
    embeddings_2d = {}
    for rep in representations:
        t_rep = time.perf_counter()
        log(f"  [t-SNE] Fitting representation: {rep} (shape={artifacts[rep]['X_val'].shape})...")
        embeddings_2d[rep] = TSNE(
            n_components=2, init="pca", learning_rate="auto", random_state=args.seed, n_jobs=-1
        ).fit_transform(artifacts[rep]["X_val"])
        log(f"  [t-SNE] Done: {rep}", t_rep)

    val_sizes = np.array([len(b) for b in bags["vae_trained_mu"]["val"]])
    exam_ids = np.repeat(np.arange(len(val_sizes)), val_sizes)
    window_labels = np.repeat(y_val, val_sizes)

    log("Rendering and saving t-SNE plots (prob & vote)...")
    fig_prob, _ = plot_embedding_votes(
        embeddings=embeddings_2d,
        artifacts=artifacts,
        exam_ids=exam_ids,
        window_labels=window_labels,
        rep_of=representations,
        mode="prob",
    )
    save_fig(fig_prob, eval_dir / "tsne_embedding_prob.png")

    fig_vote, _ = plot_embedding_votes(
        embeddings=embeddings_2d,
        artifacts=artifacts,
        exam_ids=exam_ids,
        window_labels=window_labels,
        rep_of=representations,
        mode="vote",
    )
    save_fig(fig_vote, eval_dir / "tsne_embedding_vote.png")
    log("t-SNE visualizations complete", t0)

    log("Freeing unused training/test bags from RAM...")
    del raw_tr, raw_va, raw_te, raw_splits, cond_tr, cond_va, cond_te, cond_splits, bags
    gc.collect()

    # 5. KeplerMapper (trained model only)
    t0 = time.perf_counter()
    rep = "vae_trained_mu"
    log(f"Building KeplerMapper graph for {rep}...")
    kmapper_dir = eval_dir / "kepler_mapper"
    kmapper_dir.mkdir(parents=True, exist_ok=True)

    _, s00_global_exam_ids, _ = load_s00_conn_memmap()
    val_s00_exam_ids = np.repeat(val_idx, val_sizes)
    val_global_exam_ids = s00_global_exam_ids[val_s00_exam_ids]
    val_win_ids = np.concatenate([np.arange(s) for s in val_sizes])

    window_lookup = pd.DataFrame({
        "flat_idx": np.arange(len(window_labels)),
        "val_bag_idx": exam_ids,
        "s00_exam_idx": val_s00_exam_ids,
        "global_exam_idx": val_global_exam_ids,
        "window_idx": val_win_ids,
        "label": window_labels,
    })
    window_lookup.to_csv(eval_dir / "val_window_lookup.csv", index=False)

    probe_model = artifacts[rep]["model"]
    probe_model.eval()
    X_val_t = torch.as_tensor(artifacts[rep]["X_val"], dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = probe_model(X_val_t)
        probe_probs = (
            torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            if logits.ndim == 2 and logits.shape[-1] == 2
            else torch.sigmoid(logits).squeeze(-1).cpu().numpy()
        )

    plot_kepler_mapper(
        val_mu=artifacts[rep]["X_val"],
        val_y=window_labels,
        color_values=probe_probs,
        color_label="Instance probe P(class 1)",
        out_html_path=None,  # skip heavy HTML; inspect interactively via evaluation/view_kmapper.py
        out_png_path=kmapper_dir / f"kmapper_{rep}.png",
        out_nodes_path=kmapper_dir / f"kmapper_{rep}_nodes.pt",
        out_viewer_data_path=kmapper_dir / f"kmapper_{rep}_viewer.pt",
        title=f"KeplerMapper: {model_label} {rep} (split {split_k})",
        n_cubes=args.kmapper_cubes,
        perc_overlap=args.kmapper_overlap,
        eps=args.kmapper_eps,
        random_state=args.seed,
        show=False,
    )
    gc.collect()
    log(f"KeplerMapper graph for {rep} complete", t0)
    log(f"Evaluation finished! All files saved in: {eval_dir}", t_start)


if __name__ == "__main__":
    main()

#python brainnet_vae_probe.py --run-dir runs/brainnet_vae/split7_run1_epochs600
#python brainnet_vae_probe.py --run-dir runs/brainnet_vae/split7_run1_epochs600_cond2