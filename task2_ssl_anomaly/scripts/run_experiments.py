"""Master experiment orchestrator for Task 2 (STL-10 SSL pretraining, probing, t-SNE, anomaly detection)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.amp_utils import default_num_workers  # noqa: E402
from task2_ssl_anomaly.src.analyze_features import run_feature_analysis  # noqa: E402
from task2_ssl_anomaly.src.anomaly import run_anomaly_detection  # noqa: E402
from task2_ssl_anomaly.src.eval_downstream import run_downstream_eval  # noqa: E402
from task2_ssl_anomaly.src.train_ssl import SSLTrainConfig, run_ssl_pretrain  # noqa: E402

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "stl10"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "task2_ssl_anomaly" / "splits"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "task2_ssl_anomaly" / "results"
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "task2"


def build_pretrain_matrix(include_ablations: bool = True) -> list[dict[str, Any]]:
    """Core reconstruction + contrastive runs plus augmentation/temperature ablations."""
    runs: list[dict[str, Any]] = [
        {"run_name": "vae_z128", "method": "vae", "latent_dim": 128, "kl_weight": 1e-3, "epochs": 50, "batch_size": 256},
        {"run_name": "ae_z128", "method": "ae", "latent_dim": 128, "epochs": 50, "batch_size": 256},
        {"run_name": "simclr_full_tau0p2_bs256", "method": "simclr", "aug_mode": "full", "temperature": 0.2, "epochs": 80, "batch_size": 256},
    ]
    if include_ablations:
        runs.extend(
            [
                # Ablation 1: augmentation strength (drop ColorJitter + Grayscale + Blur)
                {"run_name": "simclr_weak_tau0p2_bs256", "method": "simclr", "aug_mode": "weak", "temperature": 0.2, "epochs": 80, "batch_size": 256},
                # Ablation 2: temperature parameter tau (0.5 vs 0.2)
                {"run_name": "simclr_full_tau0p5_bs256", "method": "simclr", "aug_mode": "full", "temperature": 0.5, "epochs": 80, "batch_size": 256},
                # Ablation 3: negative-free SimSiam (contrastive collapse prevention comparison)
                {"run_name": "simsiam_full_bs256", "method": "simsiam", "aug_mode": "full", "epochs": 80, "batch_size": 256},
            ]
        )
    return runs


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="Run Task 2 full experiment pipeline")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--splits-dir", type=str, default=str(DEFAULT_SPLITS_DIR))
    p.add_argument("--unlabeled-size", type=int, default=30000)
    p.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT))
    p.add_argument("--outputs-root", type=str, default=str(DEFAULT_OUTPUTS_ROOT))
    p.add_argument("--normal-class", type=int, default=0, help="STL-10 normal class index for anomaly detection (default 0=airplane)")
    p.add_argument("--mvtec-dir", type=str, default=None, help="Optional MVTec AD category path")
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", nargs="+", default=None, help="Run only specified SSL pretrain run_names")
    p.add_argument("--no-ablations", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="Skip downloading pretrained MAE/DINO controls")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--skip-pretrain", action="store_true")
    p.add_argument("--skip-downstream", action="store_true")
    p.add_argument("--skip-features", action="store_true")
    p.add_argument("--skip-anomaly", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    splits_dir = Path(args.splits_dir)
    unlabeled_split = splits_dir / f"stl10_unlabeled_{args.unlabeled_size // 1000}k_seed{args.seed}.json"
    labeled_split = splits_dir / f"stl10_labeled_splits_seed{args.seed}.json"

    results_root = Path(args.results_root)
    outputs_root = Path(args.outputs_root)
    if args.smoke_test:
        results_root = outputs_root / "smoke_results"
        ckpt_dir = outputs_root / "smoke_checkpoints"
        feat_cache = outputs_root / "smoke_features"
        tsne_npz = feat_cache / "tsne_embeddings.npz"
        recon_npz = outputs_root / "smoke_anomaly" / "recon_examples.npz"
    else:
        ckpt_dir = outputs_root / "checkpoints"
        feat_cache = outputs_root / "features"
        tsne_npz = feat_cache / "tsne_embeddings.npz"
        recon_npz = outputs_root / "anomaly" / "recon_examples.npz"

    pretrain_res_dir = results_root / "pretrain"

    if not args.skip_pretrain:
        if args.smoke_test:
            matrix = [
                {"run_name": "vae_z128", "method": "vae", "latent_dim": 128, "kl_weight": 1e-3, "epochs": 1, "batch_size": 32},
                {"run_name": "simclr_full_tau0p2_bs256", "method": "simclr", "aug_mode": "full", "temperature": 0.2, "epochs": 1, "batch_size": 32},
                {"run_name": "simsiam_full_bs256", "method": "simsiam", "aug_mode": "full", "epochs": 1, "batch_size": 32},
            ]
        else:
            matrix = build_pretrain_matrix(include_ablations=not args.no_ablations)
            if args.only:
                allowed = set(args.only)
                matrix = [m for m in matrix if m["run_name"] in allowed]

        for item in matrix:
            run_name = item["run_name"]
            if args.skip_existing and (pretrain_res_dir / run_name / "summary.json").is_file() and (ckpt_dir / run_name / "model.pt").is_file():
                print(f"[Task2 Runner] Skipping completed SSL run: {run_name}")
                continue
            cfg = SSLTrainConfig(
                method=item["method"],
                aug_mode=item.get("aug_mode", "full"),
                temperature=item.get("temperature", 0.2),
                kl_weight=item.get("kl_weight", 1e-3),
                latent_dim=item.get("latent_dim", 128),
                epochs=item["epochs"],
                warmup_epochs=0 if args.smoke_test else 5,
                batch_size=item["batch_size"],
                num_workers=0 if args.smoke_test else args.num_workers,
                seed=args.seed,
                run_name=run_name,
                data_root=args.data_root,
                unlabeled_split_path=str(unlabeled_split),
                results_dir=str(pretrain_res_dir),
                checkpoint_dir=str(ckpt_dir),
                max_steps_per_epoch=2 if args.smoke_test else 0,
            )
            run_ssl_pretrain(cfg)

    if not args.skip_downstream:
        run_downstream_eval(
            include_pretrained=(not args.no_pretrained) and (not args.smoke_test),
            include_pca=True,
            include_supervised=True,
            shots=[10, 50] if args.smoke_test else [10, 50, 500],
            data_root=args.data_root,
            unlabeled_split_path=unlabeled_split,
            labeled_split_path=labeled_split,
            checkpoint_dir=ckpt_dir,
            feat_cache_dir=feat_cache,
            results_dir=results_root,
            num_workers=0 if args.smoke_test else args.num_workers,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )

    if not args.skip_features:
        run_feature_analysis(
            feat_cache_dir=feat_cache,
            output_json=results_root / "feature_analysis.json",
            tsne_npz=tsne_npz,
            samples_per_class=10 if args.smoke_test else 200,
            seed=args.seed,
        )

    if not args.skip_anomaly:
        run_anomaly_detection(
            vae_run="vae_z128",
            include_pretrained=(not args.no_pretrained) and (not args.smoke_test),
            normal_class=args.normal_class,
            mvtec_dir=args.mvtec_dir,
            data_root=args.data_root,
            checkpoint_dir=ckpt_dir,
            output_json=results_root / "anomaly_results.json",
            recon_npz=recon_npz,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )

    print(f"\n[Task2 Runner] Pipeline complete. Results: {results_root}")


if __name__ == "__main__":
    main()
