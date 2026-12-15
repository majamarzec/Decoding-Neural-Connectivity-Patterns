import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_SCRIPTS = {"vae": ("vae_train.py", "vae_probe.py"),
                 "sparse_vae": ("sparse_vae_train.py", "sparse_vae_probe.py"),
                 "brainnet_vae": ("brainnet_vae_train.py", "brainnet_vae_probe.py")}


def parse_args():
    parser = argparse.ArgumentParser(description="Full cross-validation runner: VAE/CVAE training + MIL probe evaluation + result aggregation")
    parser.add_argument(
        "--model",
        type=str,
        default="vae",
        choices=list(MODEL_SCRIPTS.keys()),
        help="Model family to run (vae, sparse_vae, brainnet_vae)")
    
    parser.add_argument("--splits", type=int, nargs="+", default=list(range(10)), help="List of CV splits to run")
    parser.add_argument("--run", type=int, default=1, help="Run index passed to training script")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-instances", type=int, default=150)
    parser.add_argument("--latent", type=int, default=64)
    parser.add_argument("--cond-dim", type=int, default=0, help="Conditioning vector dim (0 = unconditional, 2 = conditional)")
    parser.add_argument("--no-cond-encoder", action="store_true", help="Do not pass cond to encoder (decoder only)")

    # SparseConvVAE-specific options
    parser.add_argument("--alpha", type=float, default=0.1, help="Spike-and-slab prior probability (sparse_vae only)")
    parser.add_argument("--temp", type=float, default=0.5, help="Concrete/Gumbel temperature (sparse_vae only)")

    # BrainNetCNNVAE-specific options
    parser.add_argument("--e2e-ch", type=int, nargs="+", default=[32, 32], help="E2E channel sizes (brainnet_vae only)")
    parser.add_argument("--e2n-ch", type=int, default=64, help="E2N channel size (brainnet_vae only)")
    parser.add_argument("--n2g-ch", type=int, default=256, help="N2G channel size (brainnet_vae only)")
    parser.add_argument("--batchnorm", action="store_true", help="Use BatchNorm2d (brainnet_vae only)")

    # Optimization & regularization
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--beta-max", type=float, default=5e-4)
    parser.add_argument("--anneal-start", type=int, default=50)
    parser.add_argument("--anneal-epochs", type=int, default=50)
    parser.add_argument("--no-plateau", action="store_true", help="Disable ReduceLROnPlateau scheduler")
    parser.add_argument("--plot-every", type=int, default=50, help="Log TensorBoard images every N epochs (0 = disable)")

    # Evaluation & KeplerMapper options
    parser.add_argument("--active-thr", type=float, default=0.01, help="Variance threshold for active_mask on train")
    parser.add_argument("--kmapper-cubes", type=int, default=10, help="Number of cover cubes for KeplerMapper")
    parser.add_argument("--kmapper-overlap", type=float, default=0.35, help="Cube overlap fraction (0..1)")
    parser.add_argument("--kmapper-eps", type=float, default=0.5, help="DBSCAN epsilon radius (cosine metric)")

    # System & paths
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 recommended on NFS)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-dir", type=str, default=None, help="Parent directory for CV series (auto-named if omitted)")
    return parser.parse_args()


def run_step(cmd: list[str], log_file: Path):
    print(f"\n[CMD] {' '.join(cmd)}\n", flush=True)
    with open(log_file, "a", encoding="utf-8") as lf:
        lf.write(f"\n{'=' * 80}\n[CMD] {' '.join(cmd)}\n{'=' * 80}\n")
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        process.wait()
        if process.returncode != 0:
            raise RuntimeError(f"Command failed with exit code {process.returncode}: {' '.join(cmd)}")


def aggregate_results(exp_dir: Path):
    csv_files = sorted(exp_dir.glob("split*/eval/mil_probes_results.csv"))
    if not csv_files:
        print("[WARN] No mil_probes_results.csv files found to aggregate.", flush=True)
        return

    all_dfs = []
    active_counts = []
    val_summaries = []

    for csv_path in csv_files:
        run_folder = csv_path.parents[1]
        split_str = run_folder.name.split("_")[0].replace("split", "")
        split_val = int(split_str) if split_str.isdigit() else split_str

        df = pd.read_csv(csv_path)
        df.insert(0, "split", split_val)
        all_dfs.append(df)

        mask_path = csv_path.parent / "active_mask.npy"
        if mask_path.exists():
            mask = np.load(mask_path)
            active_counts.append({"split": split_val, "active_dims": int(mask.sum()), "total_dims": len(mask)})

        summary_json = run_folder / "summary.json"
        if summary_json.exists():
            cfg = json.loads(summary_json.read_text(encoding="utf-8"))
            val_summaries.append({
                "split": split_val,
                "best_epoch": cfg.get("best_epoch"),
                "best_val_total": cfg.get("best_val_total"),
                "best_val_recon": cfg.get("best_val_recon"),
                "best_val_mse": cfg.get("best_val_mse"),
                "best_val_kld": cfg.get("best_val_kld"),
                "best_val_r2": cfg.get("best_val_r2"),
            })

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv(exp_dir / "all_splits_raw.csv", index=False)

    numeric_cols = [c for c in full_df.select_dtypes(include=[np.number]).columns if c != "split"]
    group_cols = [c for c in full_df.columns if c not in numeric_cols and c != "split"]

    grouped = full_df.groupby(group_cols, sort=False)[numeric_cols]
    mean_df = grouped.mean()
    std_df = grouped.std(ddof=1)

    formatted = pd.DataFrame(index=mean_df.index)
    for col in numeric_cols:
        formatted[col] = [
            f"{m:.4f} ± {s:.4f}" if pd.notna(s) else f"{m:.4f}"
            for m, s in zip(mean_df[col], std_df[col])
        ]
    formatted = formatted.reset_index()

    summary_stats = pd.concat({"mean": mean_df, "std": std_df}, axis=1)
    summary_stats.to_csv(exp_dir / "summary_stats_numeric.csv")
    formatted.to_csv(exp_dir / "summary_mean_std.csv", index=False)

    md_lines = [
        f"# Cross-Validation Summary ({len(csv_files)} splits)",
        "",
        "## MIL Probe Results (Mean ± SD)",
        "",
        formatted.to_markdown(index=False),
        "",
    ]

    if active_counts:
        act_df = pd.DataFrame(active_counts)
        mean_act = act_df["active_dims"].mean()
        std_act = act_df["active_dims"].std(ddof=1)
        std_str = f" ± {std_act:.1f}" if pd.notna(std_act) else ""
        md_lines.extend([
            "## Active Latent Dimensions (Train Split)",
            f"- Mean active units: **{mean_act:.1f}{std_str}** (out of {act_df['total_dims'].iloc[0]})",
            "",
        ])

    if val_summaries:
        val_df = pd.DataFrame(val_summaries)
        val_df.to_csv(exp_dir / "val_reconstruction_metrics.csv", index=False)
        r2_mean = val_df["best_val_r2"].mean()
        r2_std = val_df["best_val_r2"].std(ddof=1)
        mse_mean = val_df["best_val_mse"].mean()
        mse_std = val_df["best_val_mse"].std(ddof=1)
        md_lines.extend([
            "## Best Checkpoint Validation Reconstruction Metrics",
            f"- Validation $R^2$: **{r2_mean:.4f} ± {r2_std:.4f}**" if pd.notna(r2_std) else f"- Validation $R^2$: **{r2_mean:.4f}**",
            f"- Validation MSE: **{mse_mean:.5f} ± {mse_std:.5f}**" if pd.notna(mse_std) else f"- Validation MSE: **{mse_mean:.5f}**",
            "",
        ])

    summary_md_path = exp_dir / "summary_mean_std.md"
    summary_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 80, flush=True)
    print(f"AGGREGATED RESULTS ({len(csv_files)} splits) -> {summary_md_path}", flush=True)
    print("=" * 80, flush=True)
    print(formatted.to_string(index=False), flush=True)
    print("=" * 80 + "\n", flush=True)


def main():
    args = parse_args()
    train_script, probe_script = MODEL_SCRIPTS[args.model]

    use_cond = args.cond_dim > 0
    model_tag = f"{args.model}_cond{args.cond_dim}" if use_cond else args.model
    base_dir = Path(args.base_dir) if args.base_dir else Path(f"runs/{model_tag}_cv")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = base_dir / f"exp_lat{args.latent}_b{args.beta_max}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_file = exp_dir / "experiment.log"

    with open(exp_dir / "cv_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(f"[INFO] Starting CV series ({model_tag}) for splits: {args.splits}", flush=True)
    print(f"[INFO] Root experiment directory: {exp_dir}", flush=True)
    print(f"[INFO] Live TensorBoard monitoring: tensorboard --logdir {exp_dir}", flush=True)

    failed_splits = []

    for split_k in args.splits:
        print(f"\n{'#' * 60}", flush=True)
        print(f"### SPLIT {split_k} ({model_tag}) ###", flush=True)
        print(f"{'#' * 60}", flush=True)

        train_cmd = [
            sys.executable, "-u", train_script,
            "--split", str(split_k),
            "--run", str(args.run),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--max-instances", str(args.max_instances),
            "--latent", str(args.latent),
            "--cond-dim", str(args.cond_dim),
            "--lr", str(args.lr),
            "--weight-decay", str(args.weight_decay),
            "--beta-max", str(args.beta_max),
            "--anneal-start", str(args.anneal_start),
            "--anneal-epochs", str(args.anneal_epochs),
            "--plot-every", str(args.plot_every),
            "--num-workers", str(args.num_workers),
            "--seed", str(args.seed),
            "--out-dir", str(exp_dir),
        ]
        if args.no_cond_encoder:
            train_cmd.append("--no-cond-encoder")
        if args.no_plateau:
            train_cmd.append("--no-plateau")

        if args.model == "sparse_vae":
            train_cmd.extend(["--alpha", str(args.alpha), "--temp", str(args.temp)])
        elif args.model == "brainnet_vae":
            train_cmd.extend([
                "--e2e-ch", *[str(ch) for ch in args.e2e_ch],
                "--e2n-ch", str(args.e2n_ch),
                "--n2g-ch", str(args.n2g_ch),
            ])
            if args.batchnorm:
                train_cmd.append("--batchnorm")

        try:
            run_step(train_cmd, log_file)

            matching_dirs = sorted(exp_dir.glob(f"split{split_k}_*"))
            if not matching_dirs:
                raise FileNotFoundError(f"No output directory found for split {split_k} in {exp_dir}")
            run_dir = matching_dirs[-1]

            eval_cmd = [
                sys.executable, "-u", probe_script,
                "--run-dir", str(run_dir),
                "--max-instances", str(args.max_instances),
                "--batch-size", str(args.batch_size),
                "--active-thr", str(args.active_thr),
                "--kmapper-cubes", str(args.kmapper_cubes),
                "--kmapper-overlap", str(args.kmapper_overlap),
                "--kmapper-eps", str(args.kmapper_eps),
                "--seed", str(args.seed),
                "--num-workers", str(args.num_workers),
            ]
            run_step(eval_cmd, log_file)

        except Exception as e:
            print(f"[ERROR] Split {split_k} failed: {e}", flush=True)
            failed_splits.append(split_k)

    aggregate_results(exp_dir)
    if failed_splits:
        print(f"[WARN] Splits finished with errors: {failed_splits}", flush=True)
    else:
        print("[INFO] All splits completed successfully!", flush=True)


if __name__ == "__main__":
    main()



#python run_cv_experiment.py --model vae --splits 0 1 2 3 4 5 6 7 8 9 --epochs 600 --beta-max 5e-4

#python run_cv_experiment.py --model vae --cond-dim 2 --splits 0 1 2 3 4 5 6 7 8 9 --epochs 600 --beta-max 5e-4

#python run_cv_experiment.py --model sparse_vae --alpha 0.1 --cond-dim 2 --splits 0 1 2 3 4 5 6 7 8 9

#python -u scripts/run_cv_experiment.py --model brainnet_vae --cond-dim 2 --e2e-ch 32 32 --e2n-ch 64 --n2g-ch 256 --splits 0 1 2 3 4 5 6 7 8 9