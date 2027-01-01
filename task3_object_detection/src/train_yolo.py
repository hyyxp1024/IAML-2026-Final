"""Fine-tune and infer one-stage YOLOv8s on PASCAL VOC 2007 via ultralytics."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

from shared.amp_utils import default_num_workers
from shared.io_utils import ensure_dir, load_json, rel_path_str, save_json
from shared.seed import get_system_info, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YOLO_YAML = PROJECT_ROOT / "data" / "voc2007" / "yolo_voc2007" / "voc2007.yaml"
DEFAULT_TEST_COCO = PROJECT_ROOT / "data" / "voc2007" / "coco_annotations" / "voc2007_test.json"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task3" / "checkpoints" / "yolov8s"
DEFAULT_PRED_DIR = PROJECT_ROOT / "outputs" / "task3" / "predictions"
DEFAULT_RES_DIR = PROJECT_ROOT / "task3_object_detection" / "results" / "train" / "yolov8s"


def _export_yolo_predictions(
    model: YOLO,
    test_images: list[dict[str, Any]],
    imgsz: int,
    conf: float,
    iou: float,
    out_path: Path,
    batch_size: int = 16,
    max_det: int = 300,
) -> list[dict[str, Any]]:
    preds: list[dict[str, Any]] = []
    file_paths = [img["file_name"] for img in test_images]
    img_ids = [int(img["id"]) for img in test_images]

    for start in range(0, len(file_paths), batch_size):
        chunk_paths = file_paths[start : start + batch_size]
        chunk_ids = img_ids[start : start + batch_size]
        results = model.predict(
            source=chunk_paths,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
            device=0 if torch.cuda.is_available() else "cpu",
        )
        for res, img_id in zip(results, chunk_ids):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            clss = res.boxes.cls.cpu().tolist()
            for b, s, c in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = b
                preds.append(
                    {
                        "image_id": img_id,
                        "category_id": int(c) + 1,  # 1..20 matching voc2007_test.json
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(s), 5),
                    }
                )
    save_json(preds, out_path, indent=None)
    return preds


def train_yolov8(
    yolo_yaml: str | Path = DEFAULT_YOLO_YAML,
    test_coco: str | Path = DEFAULT_TEST_COCO,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
    res_dir: str | Path = DEFAULT_RES_DIR,
    weights: str = "yolov8s.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch_size: int = 16,
    num_workers: int = 4,
    seed: int = 42,
    smoke_test: bool = False,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)

    ckpt_dir_p = ensure_dir(ckpt_dir)
    pred_dir_p = ensure_dir(pred_dir)
    res_dir_p = ensure_dir(res_dir)
    run_epochs = 1 if smoke_test else epochs

    print(f"\n[Task3 YOLOv8] Training {weights} on VOC2007 | epochs={run_epochs} | imgsz={imgsz} | bs={batch_size}")
    t0 = time.perf_counter()
    model = YOLO(weights)
    train_res = model.train(
        data=str(Path(yolo_yaml).resolve()),
        epochs=run_epochs,
        imgsz=320 if smoke_test else imgsz,
        batch=4 if smoke_test else batch_size,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0 if smoke_test else num_workers,
        seed=seed,
        project=str(ckpt_dir_p.resolve()),
        name="run",
        exist_ok=True,
        amp=True,
        plots=False,
        verbose=True,
        fraction=0.01 if smoke_test else 1.0,
    )
    train_sec = time.perf_counter() - t0

    run_dir = Path(train_res.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = run_dir / "weights" / "last.pt"

    # Copy ultralytics results.csv into lightweight task3 results folder
    results_csv = run_dir / "results.csv"
    if results_csv.is_file():
        shutil.copy2(results_csv, res_dir_p / "history.csv")

    eval_model = YOLO(str(best_pt))
    test_meta = load_json(test_coco)
    test_images = test_meta["images"][:8] if smoke_test else test_meta["images"]

    print(f"[Task3 YOLOv8] Exporting predictions for {len(test_images)} VOC2007 test images (selected strictly on val) ...")
    coco_out = pred_dir_p / "yolov8s_test_coco.json"
    raw_out = pred_dir_p / "yolov8s_test_raw.json"
    eval_sz = 320 if smoke_test else imgsz
    preds = _export_yolo_predictions(eval_model, test_images, imgsz=eval_sz, conf=0.001, iou=0.65, out_path=coco_out, max_det=300)
    # Use high max_det=1000 under iou=0.99 so dense scenes do not saturate candidate quota before NMS sweep
    _export_yolo_predictions(eval_model, test_images, imgsz=eval_sz, conf=0.05, iou=0.99, out_path=raw_out, max_det=1000)

    summary = {
        "model": "yolov8s",
        "display_name": "YOLOv8s",
        "base_weights": weights,
        "epochs": run_epochs,
        "imgsz": eval_sz,
        "seed": seed,
        "model_selection_protocol": "val_split_best_checkpoint_single_test_eval",
        "total_train_time_sec": round(train_sec, 2),
        "num_test_predictions": len(preds),
        "checkpoint": rel_path_str(best_pt, PROJECT_ROOT),
        "coco_predictions": rel_path_str(coco_out, PROJECT_ROOT),
        "raw_predictions": rel_path_str(raw_out, PROJECT_ROOT),
        "system_info": get_system_info(),
    }
    save_json(summary, res_dir_p / "summary.json")
    print(f"[Task3 YOLOv8] Done -> {coco_out} ({len(preds)} boxes)")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLOv8s on PASCAL VOC 2007 (Task 3)")
    p.add_argument("--yolo-yaml", type=str, default=str(DEFAULT_YOLO_YAML))
    p.add_argument("--test-coco", type=str, default=str(DEFAULT_TEST_COCO))
    p.add_argument("--ckpt-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--pred-dir", type=str, default=str(DEFAULT_PRED_DIR))
    p.add_argument("--res-dir", type=str, default=str(DEFAULT_RES_DIR))
    p.add_argument("--weights", type=str, default="yolov8s.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    train_yolov8(
        yolo_yaml=a.yolo_yaml,
        test_coco=a.test_coco,
        ckpt_dir=a.ckpt_dir,
        pred_dir=a.pred_dir,
        res_dir=a.res_dir,
        weights=a.weights,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch_size=a.batch_size,
        num_workers=a.num_workers,
        seed=a.seed,
        smoke_test=a.smoke_test,
    )
