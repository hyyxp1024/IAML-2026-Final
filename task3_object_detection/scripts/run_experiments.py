"""Master orchestrator for Task 3 (Faster R-CNN, YOLOv8s, DETR training, COCOeval, NMS & error analysis)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.amp_utils import default_num_workers  # noqa: E402
from task3_object_detection.src.analyze_errors import run_error_and_mechanism_analysis  # noqa: E402
from task3_object_detection.src.evaluate import run_evaluation  # noqa: E402
from task3_object_detection.src.train_detr import train_detr  # noqa: E402
from task3_object_detection.src.train_faster_rcnn import train_faster_rcnn  # noqa: E402
from task3_object_detection.src.train_yolo import train_yolov8  # noqa: E402

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "voc2007"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "task3_object_detection" / "results"
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "task3"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="Orchestrate all Task 3 object detection experiments")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT))
    p.add_argument("--outputs-root", type=str, default=str(DEFAULT_OUTPUTS_ROOT))
    p.add_argument("--only", nargs="+", choices=["faster_rcnn", "yolov8s", "detr"], default=None)
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--skip-analysis", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    data_root = Path(args.data_root)
    coco_dir = data_root / "coco_annotations"
    yolo_yaml = data_root / "yolo_voc2007" / "voc2007.yaml"
    test_coco = coco_dir / "voc2007_test.json"

    outputs_root = Path(args.outputs_root)
    results_root = outputs_root / "smoke_results" if args.smoke_test else Path(args.results_root)
    ckpt_root = outputs_root / ("smoke_checkpoints" if args.smoke_test else "checkpoints")
    pred_dir = outputs_root / ("smoke_predictions" if args.smoke_test else "predictions")
    query_npz = outputs_root / ("smoke_detr_queries" if args.smoke_test else "detr_queries") / "query_stats.npz"
    qual_npz = outputs_root / ("smoke_qualitative" if args.smoke_test else "qualitative") / "scene_cases.npz"

    targets = args.only or ["yolov8s", "faster_rcnn", "detr"]

    if not args.skip_train:
        if "yolov8s" in targets:
            if not (args.skip_existing and (pred_dir / "yolov8s_test_coco.json").is_file()):
                train_yolov8(
                    yolo_yaml=yolo_yaml,
                    test_coco=test_coco,
                    ckpt_dir=ckpt_root / "yolov8s",
                    pred_dir=pred_dir,
                    res_dir=results_root / "train" / "yolov8s",
                    num_workers=args.num_workers,
                    seed=args.seed,
                    smoke_test=args.smoke_test,
                )
            else:
                print("[Task3 Runner] Skipping completed yolov8s")

        if "faster_rcnn" in targets:
            if not (args.skip_existing and (pred_dir / "faster_rcnn_test_coco.json").is_file()):
                train_faster_rcnn(
                    coco_dir=coco_dir,
                    ckpt_dir=ckpt_root / "faster_rcnn",
                    pred_dir=pred_dir,
                    res_dir=results_root / "train" / "faster_rcnn",
                    num_workers=args.num_workers,
                    seed=args.seed,
                    smoke_test=args.smoke_test,
                )
            else:
                print("[Task3 Runner] Skipping completed faster_rcnn")

        if "detr" in targets:
            if not (args.skip_existing and (pred_dir / "detr_test_coco.json").is_file()):
                train_detr(
                    coco_dir=coco_dir,
                    ckpt_dir=ckpt_root / "detr",
                    pred_dir=pred_dir,
                    query_npz=query_npz,
                    res_dir=results_root / "train" / "detr",
                    num_workers=args.num_workers,
                    seed=args.seed,
                    smoke_test=args.smoke_test,
                )
            else:
                print("[Task3 Runner] Skipping completed detr")

    if not args.skip_eval:
        run_evaluation(
            test_coco=test_coco,
            pred_dir=pred_dir,
            ckpt_root=ckpt_root,
            results_dir=results_root,
            seed=args.seed,
            fast_bench=args.smoke_test,
        )

    if not args.skip_analysis:
        run_error_and_mechanism_analysis(
            test_coco=test_coco,
            pred_dir=pred_dir,
            query_npz=query_npz,
            qual_npz=qual_npz,
            results_dir=results_root,
        )

    print(f"\n[Task3 Runner] Pipeline complete. Results: {results_root}")


if __name__ == "__main__":
    main()
