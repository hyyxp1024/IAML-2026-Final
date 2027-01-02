"""Merge freshly re-trained DETR predictions & YOLOv8s T4 benchmark into existing Task 3 results.

Preserves already-completed Faster R-CNN and YOLOv8s accuracy/NMS/error/qualitative records
while updating:
  1. results/eval_summary.json       -> detectors["detr"]
  2. results/error_analysis.json     -> models["detr"]
  3. results/detr_query_analysis.json (from fresh unpadded query_stats.npz)
  4. results/qualitative_cases.json  -> each case's predictions["detr"] (exact same 9 image_ids)
  5. results/benchmark.json          -> detectors["yolov8s"] & detectors["detr"]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.io_utils import load_json, save_json  # noqa: E402
from task3_object_detection.src.analyze_errors import (  # noqa: E402
    _find_dense_overlapping_images,
    _index_gt,
    analyze_detr_queries,
    classify_detection_errors,
)
from task3_object_detection.src.data import VOC_CLASSES  # noqa: E402
from task3_object_detection.src.evaluate import benchmark_detectors, evaluate_coco_predictions  # noqa: E402

DEFAULT_TEST_COCO = PROJECT_ROOT / "data" / "voc2007" / "coco_annotations" / "voc2007_test.json"
DEFAULT_PRED_DIR = PROJECT_ROOT / "outputs" / "task3" / "predictions"
DEFAULT_CKPT_ROOT = PROJECT_ROOT / "outputs" / "task3" / "checkpoints"
DEFAULT_QUERY_NPZ = PROJECT_ROOT / "outputs" / "task3" / "detr_queries" / "query_stats.npz"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "task3_object_detection" / "results"


def patch_detr_and_yolo_benchmark(
    test_coco: Path = DEFAULT_TEST_COCO,
    pred_dir: Path = DEFAULT_PRED_DIR,
    ckpt_root: Path = DEFAULT_CKPT_ROOT,
    query_npz: Path = DEFAULT_QUERY_NPZ,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    seed: int = 42,
    fast_bench: bool = False,
) -> dict[str, Any]:
    detr_pred_path = pred_dir / "detr_test_coco.json"
    if not detr_pred_path.is_file():
        raise FileNotFoundError(f"Missing fresh DETR predictions: {detr_pred_path}")

    # 1. Update eval_summary.json -> detectors["detr"]
    eval_path = results_dir / "eval_summary.json"
    eval_summary = load_json(eval_path) if eval_path.is_file() else {"gt_json": "data/voc2007/coco_annotations/voc2007_test.json", "detectors": {}}
    detr_eval = evaluate_coco_predictions(test_coco, detr_pred_path)
    eval_summary["detectors"]["detr"] = detr_eval
    save_json(eval_summary, eval_path)
    print(
        f"[Patch Task3] DETR COCOeval | mAP@0.5={detr_eval['mAP_50']:.2f}% "
        f"| mAP@0.5:0.95={detr_eval['mAP_50_95']:.2f}% | AP_S={detr_eval['AP_S']:.2f}% "
        f"| AP_M={detr_eval['AP_M']:.2f}% | AP_L={detr_eval['AP_L']:.2f}%"
    )

    # 2. Update error_analysis.json -> models["detr"]
    gt_data = load_json(test_coco)
    _, gt_by_img, crowd_by_img = _index_gt(gt_data)
    dense_ids = _find_dense_overlapping_images(gt_by_img)
    detr_preds = load_json(detr_pred_path)

    err_path = results_dir / "error_analysis.json"
    err_data = load_json(err_path) if err_path.is_file() else {"dense_subset_count": len(dense_ids), "models": {}}
    c25 = classify_detection_errors(gt_by_img, detr_preds, conf_thresh=0.25, img_subset=None, crowd_by_img=crowd_by_img)
    c50 = classify_detection_errors(gt_by_img, detr_preds, conf_thresh=0.50, img_subset=None, crowd_by_img=crowd_by_img)
    d25 = classify_detection_errors(gt_by_img, detr_preds, conf_thresh=0.25, img_subset=dense_ids, crowd_by_img=crowd_by_img)
    err_data["models"]["detr"] = {"conf_0p25": c25, "conf_0p50": c50, "dense_conf_0p25": d25}
    save_json(err_data, err_path)
    print(
        f"[Patch Task3] DETR Errors @0.25 | P={c25['precision']:.2f}% R={c25['recall']:.2f}% "
        f"| Loc={c25['localization_err']} Cls={c25['classification_err']} Bg={c25['background_fp']} "
        f"Dup={c25['duplicate_fp']} IgnDiff={c25['ignored_difficult']} Miss={c25['missed_gt']}"
    )

    # 3. Recompute detr_query_analysis.json from fresh unpadded query_stats.npz
    if query_npz.is_file():
        q_analysis = analyze_detr_queries(query_npz, conf_thresh=0.5)
        save_json(q_analysis, results_dir / "detr_query_analysis.json")
        print(f"[Patch Task3] Updated detr_query_analysis.json (avg active queries/img={q_analysis['avg_active_queries_per_img']:.3f})")

    # 4. Update DETR predictions inside existing 9 qualitative cases (preserving faster_rcnn & yolov8s)
    qual_path = results_dir / "qualitative_cases.json"
    if qual_path.is_file():
        qual = load_json(qual_path)
        conf_th = float(qual.get("conf_thresh", 0.35))
        needed_ids = {int(c["image_id"]) for c in qual.get("cases", [])}
        detr_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for p in detr_preds:
            iid = int(p["image_id"])
            if iid in needed_ids and float(p["score"]) >= conf_th:
                detr_by_img[iid].append(p)
        for case in qual.get("cases", []):
            iid = int(case["image_id"])
            plist = sorted(detr_by_img.get(iid, []), key=lambda x: -float(x["score"]))
            case["predictions"]["detr"] = [
                {
                    "category_id": int(p["category_id"]),
                    "name": VOC_CLASSES[int(p["category_id"]) - 1],
                    "bbox": p["bbox"],
                    "score": round(float(p["score"]), 4),
                }
                for p in plist
            ]
        save_json(qual, qual_path)
        print(f"[Patch Task3] Updated DETR predictions in {len(qual.get('cases', []))} qualitative cases")

    # 5. Patch YOLOv8s (and refresh DETR) benchmark on the same GPU
    bench_path = results_dir / "benchmark.json"
    bench_existing = load_json(bench_path) if bench_path.is_file() else {"detectors": {}}
    bench_new = benchmark_detectors(ckpt_root, img_size=640, seed=seed, fast=fast_bench, targets=["yolov8s", "detr"])
    for k in ("yolov8s", "detr"):
        if k in bench_new.get("detectors", {}):
            bench_existing.setdefault("detectors", {})[k] = bench_new["detectors"][k]
    save_json(bench_existing, bench_path)
    y_b = bench_existing["detectors"].get("yolov8s", {})
    if "error" in y_b:
        raise RuntimeError(f"YOLOv8s benchmark still failed: {y_b['error']}")
    print(
        f"[Patch Task3] YOLOv8s benchmark | params={y_b.get('params_m')}M | MACs={y_b.get('macs_g')}G "
        f"| {y_b.get('mean_ms')} ms ({y_b.get('fps')} FPS)"
    )
    return {"eval_detr": detr_eval, "benchmark_yolov8s": y_b}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="Merge fixed DETR results & YOLOv8s benchmark into existing Task 3 results")
    p.add_argument("--test-coco", type=str, default=str(DEFAULT_TEST_COCO))
    p.add_argument("--pred-dir", type=str, default=str(DEFAULT_PRED_DIR))
    p.add_argument("--ckpt-root", type=str, default=str(DEFAULT_CKPT_ROOT))
    p.add_argument("--query-npz", type=str, default=str(DEFAULT_QUERY_NPZ))
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fast-bench", action="store_true")
    a = p.parse_args()
    patch_detr_and_yolo_benchmark(
        test_coco=Path(a.test_coco),
        pred_dir=Path(a.pred_dir),
        ckpt_root=Path(a.ckpt_root),
        query_npz=Path(a.query_npz),
        results_dir=Path(a.results_dir),
        seed=a.seed,
        fast_bench=a.fast_bench,
    )


if __name__ == "__main__":
    main()
