"""Master experiment runner for Task 1 (Training, Ablation, Benchmark, Robustness, Explainability)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.amp_utils import default_num_workers  # noqa: E402
from shared.io_utils import load_json, save_csv, save_json  # noqa: E402
from task1_cls_robustness.src.audit_overlap import run_overlap_audit  # noqa: E402
from task1_cls_robustness.src.benchmark import run_benchmark  # noqa: E402
from task1_cls_robustness.src.explain import run_explain  # noqa: E402
from task1_cls_robustness.src.robustness import run_robustness  # noqa: E402
from task1_cls_robustness.src.train import TrainConfig, run_training  # noqa: E402

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task1_cls_robustness" / "splits" / "imagenette_20pct_seed42.json"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "task1_cls_robustness" / "results"
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "task1"


def build_experiment_matrix(include_ablation: bool = True) -> list[dict[str, Any]]:
    """Return ordered list of all Task 1 training configurations."""
    # Finetune runs first (fast verification), followed by Scratch runs
    matrix: list[dict[str, Any]] = [
        {"run_name": "resnet18_20pct_finetune", "model": "resnet18", "data_fraction": "20pct", "init_mode": "finetune", "aug_mode": "finetune"},
        {"run_name": "vit_small_20pct_finetune", "model": "vit_small", "data_fraction": "20pct", "init_mode": "finetune", "aug_mode": "finetune"},
        {"run_name": "resnet18_100pct_finetune", "model": "resnet18", "data_fraction": "100pct", "init_mode": "finetune", "aug_mode": "finetune"},
        {"run_name": "vit_small_100pct_finetune", "model": "vit_small", "data_fraction": "100pct", "init_mode": "finetune", "aug_mode": "finetune"},
        {"run_name": "resnet18_20pct_scratch", "model": "resnet18", "data_fraction": "20pct", "init_mode": "scratch", "aug_mode": "strong"},
        {"run_name": "vit_small_20pct_scratch", "model": "vit_small", "data_fraction": "20pct", "init_mode": "scratch", "aug_mode": "strong"},
        {"run_name": "resnet18_100pct_scratch", "model": "resnet18", "data_fraction": "100pct", "init_mode": "scratch", "aug_mode": "strong"},
        {"run_name": "vit_small_100pct_scratch", "model": "vit_small", "data_fraction": "100pct", "init_mode": "scratch", "aug_mode": "strong"},
    ]
    if include_ablation:
        matrix.extend(
            [
                {"run_name": "resnet18_20pct_scratch_basic", "model": "resnet18", "data_fraction": "20pct", "init_mode": "scratch", "aug_mode": "basic"},
                {"run_name": "vit_small_20pct_scratch_basic", "model": "vit_small", "data_fraction": "20pct", "init_mode": "scratch", "aug_mode": "basic"},
            ]
        )
    return matrix


def aggregate_run_summaries(runs_dir: Path, results_root: Path) -> list[dict[str, Any]]:
    """Collect all completed run summary.json files into one table (JSON + CSV)."""
    summaries: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return summaries
    for sub in sorted(runs_dir.iterdir()):
        summary_file = sub / "summary.json"
        if summary_file.is_file():
            summaries.append(load_json(summary_file))
    if summaries:
        save_json(summaries, results_root / "all_runs_summary.json")
        save_csv(summaries, results_root / "all_runs_summary.csv")
    return summaries


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="Orchestrate all Task 1 experiments")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT))
    p.add_argument("--outputs-root", type=str, default=str(DEFAULT_OUTPUTS_ROOT))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", nargs="+", default=None, help="Run only specified run_names")
    p.add_argument("--no-ablation", action="store_true", help="Skip 20% basic-aug regularization ablation")
    p.add_argument("--skip-existing", action="store_true", help="Skip runs that already have summary.json and best.pt")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-benchmark", action="store_true")
    p.add_argument("--skip-robustness", action="store_true")
    p.add_argument("--skip-explain", action="store_true")
    p.add_argument("--skip-audit", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Fast end-to-end verification across all pipeline stages")
    args = p.parse_args()

    results_root = Path(args.results_root)
    outputs_root = Path(args.outputs_root)
    if args.smoke_test:
        results_root = outputs_root / "smoke_results"
        ckpt_dir = outputs_root / "smoke_checkpoints"
        explain_npz = outputs_root / "smoke_explain" / "explain_maps.npz"
        demo_npz = outputs_root / "smoke_robustness" / "perturbation_examples.npz"
    else:
        ckpt_dir = outputs_root / "checkpoints"
        explain_npz = outputs_root / "explain" / "explain_maps.npz"
        demo_npz = outputs_root / "robustness" / "perturbation_examples.npz"

    runs_dir = results_root / "runs"

    if not args.skip_train:
        if args.smoke_test:
            matrix = [
                {"run_name": "resnet18_100pct_finetune", "model": "resnet18", "data_fraction": "100pct", "init_mode": "finetune", "aug_mode": "finetune"},
                {"run_name": "vit_small_100pct_finetune", "model": "vit_small", "data_fraction": "100pct", "init_mode": "finetune", "aug_mode": "finetune"},
                {"run_name": "vit_small_20pct_scratch", "model": "vit_small", "data_fraction": "20pct", "init_mode": "scratch", "aug_mode": "strong"},
            ]
        else:
            matrix = build_experiment_matrix(include_ablation=not args.no_ablation)
            if args.only:
                allowed = set(args.only)
                matrix = [m for m in matrix if m["run_name"] in allowed]

        for item in matrix:
            run_name = item["run_name"]
            summary_path = runs_dir / run_name / "summary.json"
            best_ckpt = ckpt_dir / run_name / "best.pt"
            if args.skip_existing and summary_path.is_file() and best_ckpt.is_file():
                print(f"[Runner] Skipping existing completed run: {run_name}")
                continue

            cfg = TrainConfig(
                model=item["model"],
                data_fraction=item["data_fraction"],
                init_mode=item["init_mode"],
                aug_mode=item["aug_mode"],
                epochs=1 if args.smoke_test else 0,
                warmup_epochs=0 if args.smoke_test else -1,
                batch_size=32 if args.smoke_test else args.batch_size,
                eval_batch_size=64 if args.smoke_test else args.eval_batch_size,
                num_workers=0 if args.smoke_test else args.num_workers,
                seed=args.seed,
                run_name=run_name,
                data_root=args.data_root,
                split_path=args.split_path,
                results_dir=str(runs_dir),
                checkpoint_dir=str(ckpt_dir),
                max_steps_per_epoch=2 if args.smoke_test else 0,
                max_eval_batches=2 if args.smoke_test else 0,
            )
            run_training(cfg)

        aggregate_run_summaries(runs_dir, results_root)

    if not args.skip_benchmark:
        run_benchmark(
            models=["resnet18", "vit_small"],
            batch_sizes=[1, 32, 64],
            img_size=224,
            seed=args.seed,
            output_path=results_root / "benchmark.json",
            fast=args.smoke_test,
        )

    if not args.skip_robustness:
        rob_runs = ["resnet18_100pct_finetune", "vit_small_100pct_finetune"] if args.smoke_test else None
        run_robustness(
            runs=rob_runs,
            data_root=args.data_root,
            split_path=args.split_path,
            checkpoint_dir=ckpt_dir,
            output_path=results_root / "robustness.json",
            demo_npz=demo_npz,
            batch_size=64 if args.smoke_test else args.eval_batch_size,
            num_workers=0 if args.smoke_test else args.num_workers,
            seed=args.seed,
            max_batches=2 if args.smoke_test else 0,
        )

    if not args.skip_explain:
        run_explain(
            cnn_run="resnet18_100pct_finetune",
            vit_run="vit_small_100pct_finetune",
            data_root=args.data_root,
            split_path=args.split_path,
            checkpoint_dir=ckpt_dir,
            summary_json=results_root / "explain_summary.json",
            maps_npz=explain_npz,
            stat_samples_per_class=2 if args.smoke_test else 50,
            batch_size=64,
            num_workers=0 if args.smoke_test else args.num_workers,
            seed=args.seed,
        )

    if not args.skip_audit and not args.smoke_test:
        run_overlap_audit(
            data_root=args.data_root,
            split_path=args.split_path,
            checkpoint_dir=ckpt_dir,
            output_json=results_root / "overlap_audit.json",
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )

    print(f"\n[Runner] Task 1 pipeline completed. Results directory: {results_root}")


if __name__ == "__main__":
    main()
