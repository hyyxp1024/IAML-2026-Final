"""Unified COCOeval accuracy (mAP@0.5, mAP@0.5:0.95, AP_S/M/L) & GPU efficiency benchmark for Task 3."""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fvcore.nn import FlopCountAnalysis
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from transformers import DetrConfig, DetrForObjectDetection
from ultralytics import YOLO

from shared.io_utils import load_json, save_json
from shared.seed import get_system_info, set_seed
from task3_object_detection.src.data import VOC_CLASSES
from task3_object_detection.src.train_faster_rcnn import build_faster_rcnn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_COCO = PROJECT_ROOT / "data" / "voc2007" / "coco_annotations" / "voc2007_test.json"
DEFAULT_PRED_DIR = PROJECT_ROOT / "outputs" / "task3" / "predictions"
DEFAULT_CKPT_ROOT = PROJECT_ROOT / "outputs" / "task3" / "checkpoints"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "task3_object_detection" / "results"


def evaluate_coco_predictions(gt_json: Path, pred_json: Path, img_ids: list[int] | None = None) -> dict[str, Any]:
    """Run official pycocotools COCOeval returning mAP@0.5, mAP@0.5:0.95, AP_S/M/L, and per-class AP."""
    preds = load_json(pred_json)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_json))
        if not preds:
            return {"mAP_50_95": 0.0, "mAP_50": 0.0, "mAP_75": 0.0, "AP_S": 0.0, "AP_M": 0.0, "AP_L": 0.0, "per_class": []}
        coco_dt = coco_gt.loadRes(preds)
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        if img_ids is not None:
            ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    stats = ev.stats.tolist()
    # Extract per-class AP@0.5:0.95 and AP@0.5 from precision tensor: [T, R, K, A, M]
    precisions = ev.eval["precision"]  # (10 IoU, 101 Rec, K classes, 4 areas, 3 maxDets)
    per_class: list[dict[str, Any]] = []
    for k, cls_name in enumerate(VOC_CLASSES):
        p_all = precisions[:, :, k, 0, -1]
        p_50 = precisions[0, :, k, 0, -1]
        ap_all = float(np.mean(p_all[p_all > -1])) if np.any(p_all > -1) else 0.0
        ap_50 = float(np.mean(p_50[p_50 > -1])) if np.any(p_50 > -1) else 0.0
        per_class.append(
            {
                "category_id": k + 1,
                "name": cls_name,
                "AP_50_95": round(100.0 * ap_all, 3),
                "AP_50": round(100.0 * ap_50, 3),
            }
        )

    return {
        "num_predictions": len(preds),
        "mAP_50_95": round(100.0 * stats[0], 3),
        "mAP_50": round(100.0 * stats[1], 3),
        "mAP_75": round(100.0 * stats[2], 3),
        "AP_S": round(100.0 * stats[3], 3),
        "AP_M": round(100.0 * stats[4], 3),
        "AP_L": round(100.0 * stats[5], 3),
        "AR_1": round(100.0 * stats[6], 3),
        "AR_10": round(100.0 * stats[7], 3),
        "AR_100": round(100.0 * stats[8], 3),
        "per_class": per_class,
    }


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


@torch.inference_mode()
def _time_detector(run_fn: Any, device: torch.device, warmup: int, iters: int) -> dict[str, float]:
    _clear_cuda(device)
    for _ in range(warmup):
        run_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    ms_list: list[float] = []
    if device.type == "cuda":
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            run_fn()
            e.record()
            torch.cuda.synchronize(device)
            ms_list.append(float(s.elapsed_time(e)))
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            run_fn()
            ms_list.append((time.perf_counter() - t0) * 1000.0)
        peak_vram = 0.0

    mean_ms = statistics.mean(ms_list)
    std_ms = statistics.stdev(ms_list) if len(ms_list) > 1 else 0.0
    return {
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(std_ms, 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
        "peak_vram_mb": peak_vram,
    }


def _safe_fvcore_macs_g(module: torch.nn.Module, dummy_input: Any) -> float | None:
    try:
        module_cpu = module.to("cpu").eval()
        fa = FlopCountAnalysis(module_cpu, dummy_input)
        fa.unsupported_ops_warnings(False)
        fa.uncalled_modules_warnings(False)
        return round(float(fa.total()) / 1e9, 3)
    except Exception:
        return None


def benchmark_detectors(
    ckpt_root: Path,
    img_size: int = 640,
    seed: int = 42,
    fast: bool = False,
) -> dict[str, Any]:
    """Measure Params, MACs/FLOPs, end-to-end BS=1 FPS, and peak VRAM at 640x640."""
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    warmup = 5 if fast else 20
    iters = 15 if fast else 100

    out: dict[str, Any] = {"system_info": get_system_info(), "img_size": img_size, "detectors": {}}

    # 1. Faster R-CNN (ResNet50-FPN-v2)
    print("[Task3 Benchmark] Profiling Faster R-CNN (ResNet50-FPN-v2) ...")
    frcnn = build_faster_rcnn(num_classes=len(VOC_CLASSES) + 1, pretrained=False)
    frcnn_params = int(sum(p.numel() for p in frcnn.parameters()))
    frcnn_macs_g = _safe_fvcore_macs_g(frcnn, ([torch.randn(3, img_size, img_size)],))
    frcnn = frcnn.to(device).eval()
    x_list = [torch.randn(3, img_size, img_size, device=device)]
    frcnn_timing = _time_detector(lambda: frcnn(x_list), device, warmup=warmup, iters=iters)
    out["detectors"]["faster_rcnn"] = {
        "display_name": "Faster R-CNN (ResNet50-FPN-v2)",
        "params_total": frcnn_params,
        "params_m": round(frcnn_params / 1e6, 3),
        "macs_g": frcnn_macs_g,
        "flops_2x_g": round(2.0 * frcnn_macs_g, 3) if frcnn_macs_g is not None else None,
        **frcnn_timing,
    }
    del frcnn, x_list
    _clear_cuda(device)

    # 2. YOLOv8s
    yolo_ckpt = ckpt_root / "yolov8s" / "run" / "weights" / "best.pt"
    yolo_src = str(yolo_ckpt) if yolo_ckpt.is_file() else "yolov8s.pt"
    print(f"[Task3 Benchmark] Profiling YOLOv8s ({yolo_src}) ...")
    try:
        yolo = YOLO(yolo_src)
        yolo_mod = yolo.model
        yolo_params = int(sum(p.numel() for p in yolo_mod.parameters()))
        yolo_macs_g = _safe_fvcore_macs_g(yolo_mod, torch.randn(1, 3, img_size, img_size))
        yolo_mod = yolo_mod.to(device).eval()
        x_yolo = torch.randn(1, 3, img_size, img_size, device=device)
        yolo_timing = _time_detector(lambda: yolo_mod(x_yolo), device, warmup=warmup, iters=iters)
        out["detectors"]["yolov8s"] = {
            "display_name": "YOLOv8s",
            "params_total": yolo_params,
            "params_m": round(yolo_params / 1e6, 3),
            "macs_g": yolo_macs_g,
            "flops_2x_g": round(2.0 * yolo_macs_g, 3) if yolo_macs_g is not None else None,
            **yolo_timing,
        }
        del yolo, yolo_mod, x_yolo
        _clear_cuda(device)
    except Exception as e:
        out["detectors"]["yolov8s"] = {"error": str(e)}

    # 3. DETR (ResNet-50)
    print("[Task3 Benchmark] Profiling DETR (ResNet-50) ...")
    detr_dir = ckpt_root / "detr"
    if (detr_dir / "config.json").is_file():
        detr = DetrForObjectDetection.from_pretrained(detr_dir)
    else:
        detr = DetrForObjectDetection(DetrConfig(num_labels=len(VOC_CLASSES), use_pretrained_backbone=False))
    detr_params = int(sum(p.numel() for p in detr.parameters()))
    detr_macs_g = _safe_fvcore_macs_g(detr, (torch.randn(1, 3, img_size, img_size),))
    detr = detr.to(device).eval()
    x_detr = torch.randn(1, 3, img_size, img_size, device=device)
    detr_timing = _time_detector(lambda: detr(pixel_values=x_detr), device, warmup=warmup, iters=iters)
    out["detectors"]["detr"] = {
        "display_name": "DETR (ResNet-50)",
        "params_total": detr_params,
        "params_m": round(detr_params / 1e6, 3),
        "macs_g": detr_macs_g,
        "flops_2x_g": round(2.0 * detr_macs_g, 3) if detr_macs_g is not None else None,
        **detr_timing,
    }
    del detr, x_detr
    _clear_cuda(device)
    return out


def run_evaluation(
    test_coco: str | Path = DEFAULT_TEST_COCO,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
    ckpt_root: str | Path = DEFAULT_CKPT_ROOT,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    img_size: int = 640,
    seed: int = 42,
    fast_bench: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    gt_path = Path(test_coco)
    pred_root = Path(pred_dir)
    res_root = Path(results_dir)

    detectors = {
        "faster_rcnn": pred_root / "faster_rcnn_test_coco.json",
        "yolov8s": pred_root / "yolov8s_test_coco.json",
        "detr": pred_root / "detr_test_coco.json",
    }

    eval_summary: dict[str, Any] = {"gt_json": str(gt_path), "detectors": {}}
    for name, p_path in detectors.items():
        if not p_path.is_file():
            print(f"[Task3 Eval] Missing predictions for {name}: {p_path} (skipped)")
            continue
        metrics = evaluate_coco_predictions(gt_path, p_path)
        eval_summary["detectors"][name] = metrics
        print(
            f"[Task3 Eval] {name:12s} | mAP@0.5={metrics['mAP_50']:5.2f}% | mAP@0.5:0.95={metrics['mAP_50_95']:5.2f}% "
            f"| AP_S={metrics['AP_S']:5.2f}% | AP_M={metrics['AP_M']:5.2f}% | AP_L={metrics['AP_L']:5.2f}%"
        )

    save_json(eval_summary, res_root / "eval_summary.json")
    bench = benchmark_detectors(Path(ckpt_root), img_size=img_size, seed=seed, fast=fast_bench)
    save_json(bench, res_root / "benchmark.json")
    print(f"[Task3 Eval] Saved eval_summary.json & benchmark.json under {res_root}")
    return eval_summary, bench


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Task 3 detectors (COCOeval + GPU efficiency)")
    p.add_argument("--test-coco", type=str, default=str(DEFAULT_TEST_COCO))
    p.add_argument("--pred-dir", type=str, default=str(DEFAULT_PRED_DIR))
    p.add_argument("--ckpt-root", type=str, default=str(DEFAULT_CKPT_ROOT))
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fast-bench", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_evaluation(
        test_coco=a.test_coco,
        pred_dir=a.pred_dir,
        ckpt_root=a.ckpt_root,
        results_dir=a.results_dir,
        img_size=a.img_size,
        seed=a.seed,
        fast_bench=a.fast_bench,
    )
