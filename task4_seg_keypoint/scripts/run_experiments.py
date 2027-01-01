"""Master orchestrator for Task 4 (Segmentation, SAM prompts, Human Keypoints, and FP16/INT8 Quantization)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.amp_utils import default_num_workers  # noqa: E402
from task4_seg_keypoint.src.eval_sam import run_sam_evaluation  # noqa: E402
from task4_seg_keypoint.src.quantize import run_quantization_benchmark  # noqa: E402
from task4_seg_keypoint.src.train_keypoint import run_all_keypoint_experiments  # noqa: E402
from task4_seg_keypoint.src.train_seg import run_all_seg_experiments  # noqa: E402

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "coco2017_person"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task4_seg_keypoint" / "splits" / "coco_person_2000_500_seed42.json"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "task4_seg_keypoint" / "results"
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "task4"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="Run all Task 4 experiments")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT))
    p.add_argument("--outputs-root", type=str, default=str(DEFAULT_OUTPUTS_ROOT))
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--skip-seg", action="store_true")
    p.add_argument("--skip-sam", action="store_true")
    p.add_argument("--skip-keypoint", action="store_true")
    p.add_argument("--skip-quantize", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    outputs_root = Path(args.outputs_root)
    results_root = outputs_root / "smoke_results" if args.smoke_test else Path(args.results_root)
    ckpt_root = outputs_root / ("smoke_checkpoints" if args.smoke_test else "checkpoints")
    seg_ex_npz = outputs_root / ("smoke_seg" if args.smoke_test else "seg") / "seg_examples.npz"
    sam_ex_npz = outputs_root / ("smoke_seg" if args.smoke_test else "seg") / "sam_examples.npz"
    kp_ex_npz = outputs_root / ("smoke_keypoint" if args.smoke_test else "keypoint") / "kp_examples.npz"
    onnx_dir = outputs_root / ("smoke_onnx" if args.smoke_test else "onnx")

    if not args.skip_seg:
        run_all_seg_experiments(
            data_root=args.data_root,
            split_path=args.split_path,
            ckpt_dir=ckpt_root / "seg",
            results_dir=results_root / "seg",
            examples_npz=seg_ex_npz,
            num_workers=args.num_workers,
            seed=args.seed,
            skip_existing=args.skip_existing,
            smoke_test=args.smoke_test,
        )

    if not args.skip_sam and not args.smoke_test:
        if not (args.skip_existing and (results_root / "seg" / "sam_results.json").is_file()):
            run_sam_evaluation(
                data_root=args.data_root,
                split_path=args.split_path,
                output_json=results_root / "seg" / "sam_results.json",
                examples_npz=sam_ex_npz,
                seed=args.seed,
            )
        else:
            print("[Task4 Runner] Skipping completed SAM evaluation")

    if not args.skip_keypoint:
        run_all_keypoint_experiments(
            data_root=args.data_root,
            split_path=args.split_path,
            ckpt_dir=ckpt_root / "keypoint",
            results_dir=results_root / "keypoint",
            examples_npz=kp_ex_npz,
            num_workers=args.num_workers,
            seed=args.seed,
            skip_existing=args.skip_existing,
            smoke_test=args.smoke_test,
        )

    if not args.skip_quantize:
        run_quantization_benchmark(
            data_root=args.data_root,
            split_path=args.split_path,
            ckpt_root=ckpt_root,
            onnx_dir=onnx_dir,
            output_json=results_root / "quantization_results.json",
            seed=args.seed,
            fast=args.smoke_test,
        )

    print(f"\n[Task4 Runner] Pipeline complete. Results: {results_root}")


if __name__ == "__main__":
    main()
