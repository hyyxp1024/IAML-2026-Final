"""Fine-tune and infer two-stage Faster R-CNN (ResNet50-FPN-v2) on PASCAL VOC 2007."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from shared.io_utils import ensure_dir, save_csv, save_json
from shared.seed import get_system_info, make_generator, seed_worker, set_seed
from task3_object_detection.src.data import VOC_CLASSES, VOCCocoDetectionDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COCO_DIR = PROJECT_ROOT / "data" / "voc2007" / "coco_annotations"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task3" / "checkpoints" / "faster_rcnn"
DEFAULT_PRED_DIR = PROJECT_ROOT / "outputs" / "task3" / "predictions"
DEFAULT_RES_DIR = PROJECT_ROOT / "task3_object_detection" / "results" / "train" / "faster_rcnn"


def build_faster_rcnn(num_classes: int = 21, pretrained: bool = True) -> torch.nn.Module:
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def _collate_fn(batch: list[Any]) -> tuple[list[Any], list[Any]]:
    return tuple(zip(*batch))


@torch.inference_mode()
def export_predictions(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    coco_out: Path,
    raw_out: Path | None = None,
    max_batches: int = 0,
) -> list[dict[str, Any]]:
    """Run inference on VOC2007 test and save standard COCO predictions (+ optional loose-NMS raw)."""
    model.eval()
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)

    # Standard operating config (low score_thresh=0.001 for accurate COCOeval PR curves)
    model.roi_heads.score_thresh = 0.001
    model.roi_heads.nms_thresh = 0.5
    model.roi_heads.detections_per_img = 300

    coco_preds: list[dict[str, Any]] = []
    for step, (images, targets) in enumerate(test_loader):
        if max_batches > 0 and step >= max_batches:
            break
        imgs_gpu = [im.to(device, non_blocking=True) for im in images]
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            outputs = model(imgs_gpu)
        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"].item())
            boxes = out["boxes"].float().cpu().tolist()
            scores = out["scores"].float().cpu().tolist()
            labels = out["labels"].cpu().tolist()
            for b, s, l in zip(boxes, scores, labels):
                x1, y1, x2, y2 = b
                coco_preds.append(
                    {
                        "image_id": img_id,
                        "category_id": int(l),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(s), 5),
                    }
                )
    save_json(coco_preds, coco_out, indent=None)

    if raw_out is not None:
        # Loose NMS export (nms=0.99, conf=0.05) so downstream NMS sweep can apply exact batched_nms
        model.roi_heads.score_thresh = 0.05
        model.roi_heads.nms_thresh = 0.99
        model.roi_heads.detections_per_img = 300
        raw_preds: list[dict[str, Any]] = []
        for step, (images, targets) in enumerate(test_loader):
            if max_batches > 0 and step >= max_batches:
                break
            imgs_gpu = [im.to(device, non_blocking=True) for im in images]
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                outputs = model(imgs_gpu)
            for out, tgt in zip(outputs, targets):
                img_id = int(tgt["image_id"].item())
                boxes = out["boxes"].float().cpu().tolist()
                scores = out["scores"].float().cpu().tolist()
                labels = out["labels"].cpu().tolist()
                for b, s, l in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = b
                    raw_preds.append(
                        {
                            "image_id": img_id,
                            "category_id": int(l),
                            "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                            "score": round(float(s), 5),
                        }
                    )
        save_json(raw_preds, raw_out, indent=None)

    return coco_preds


def train_faster_rcnn(
    coco_dir: str | Path = DEFAULT_COCO_DIR,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
    res_dir: str | Path = DEFAULT_RES_DIR,
    epochs: int = 12,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    num_workers: int = 4,
    seed: int = 42,
    smoke_test: bool = False,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)

    coco_dir_p = Path(coco_dir)
    train_ds = VOCCocoDetectionDataset(coco_dir_p / "voc2007_trainval.json", hflip_prob=0.5)
    test_ds = VOCCocoDetectionDataset(coco_dir_p / "voc2007_test.json", hflip_prob=0.0)

    train_loader = DataLoader(
        train_ds,
        batch_size=2 if smoke_test else batch_size,
        shuffle=True,
        num_workers=0 if smoke_test else num_workers,
        collate_fn=_collate_fn,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=2 if smoke_test else batch_size,
        shuffle=False,
        num_workers=0 if smoke_test else num_workers,
        collate_fn=_collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    model = build_faster_rcnn(num_classes=len(VOC_CLASSES) + 1, pretrained=not smoke_test).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    run_epochs = 1 if smoke_test else epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, run_epochs), eta_min=lr * 0.05)

    ckpt_dir_p = ensure_dir(ckpt_dir)
    pred_dir_p = ensure_dir(pred_dir)
    res_dir_p = ensure_dir(res_dir)

    print(f"\n[Task3 FasterRCNN] Training on VOC2007 ({len(train_ds)} imgs) | epochs={run_epochs} | bs={batch_size}x{grad_accum}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, Any]] = []
    t0_total = time.perf_counter()
    max_steps = 2 if smoke_test else 0

    for epoch in range(1, run_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (images, targets) in enumerate(train_loader):
            if max_steps > 0 and step >= max_steps:
                break
            imgs_gpu = [im.to(device, non_blocking=True) for im in images]
            tgts_gpu = [{k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]

            # Skip empty-target batches safely
            if any(t["boxes"].numel() == 0 for t in tgts_gpu):
                continue

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                loss_dict = model(imgs_gpu, tgts_gpu)
                loss = sum(loss_dict.values()) / float(grad_accum)

            loss.backward()
            if (step + 1) % grad_accum == 0 or (max_steps > 0 and step + 1 == max_steps) or (step + 1 == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(loss.item()) * float(grad_accum)
            n_steps += 1

        scheduler.step()
        ep_sec = time.perf_counter() - t_ep
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
        row = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_loss": round(loss_sum / max(1, n_steps), 5),
            "epoch_time_sec": round(ep_sec, 2),
            "peak_vram_mb": peak_vram,
        }
        history.append(row)
        save_csv(history, res_dir_p / "history.csv")
        print(f"  Epoch {epoch:02d}/{run_epochs:02d} | lr={row['lr']:.2e} | train_loss={row['train_loss']:.4f} ({ep_sec:.1f}s)")

    ckpt_path = ckpt_dir_p / "best.pt"
    torch.save({"model": "faster_rcnn_r50_fpn_v2", "state_dict": model.state_dict(), "epochs": run_epochs}, ckpt_path)

    print("[Task3 FasterRCNN] Exporting VOC2007 test predictions (standard & raw for NMS sweep) ...")
    coco_out = pred_dir_p / "faster_rcnn_test_coco.json"
    raw_out = pred_dir_p / "faster_rcnn_test_raw.json"
    preds = export_predictions(model, test_loader, device, coco_out=coco_out, raw_out=raw_out, max_batches=2 if smoke_test else 0)

    summary = {
        "model": "faster_rcnn",
        "display_name": "Faster R-CNN (ResNet50-FPN-v2)",
        "epochs": run_epochs,
        "seed": seed,
        "final_train_loss": history[-1]["train_loss"],
        "total_train_time_sec": round(time.perf_counter() - t0_total, 2),
        "peak_train_vram_mb": history[-1]["peak_vram_mb"],
        "num_test_predictions": len(preds),
        "checkpoint": str(ckpt_path),
        "coco_predictions": str(coco_out),
        "raw_predictions": str(raw_out),
        "system_info": get_system_info(),
    }
    save_json(summary, res_dir_p / "summary.json")
    print(f"[Task3 FasterRCNN] Done -> {coco_out} ({len(preds)} boxes)")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Faster R-CNN on PASCAL VOC 2007 (Task 3)")
    p.add_argument("--coco-dir", type=str, default=str(DEFAULT_COCO_DIR))
    p.add_argument("--ckpt-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--pred-dir", type=str, default=str(DEFAULT_PRED_DIR))
    p.add_argument("--res-dir", type=str, default=str(DEFAULT_RES_DIR))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    train_faster_rcnn(
        coco_dir=a.coco_dir,
        ckpt_dir=a.ckpt_dir,
        pred_dir=a.pred_dir,
        res_dir=a.res_dir,
        epochs=a.epochs,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        lr=a.lr,
        num_workers=a.num_workers,
        seed=a.seed,
        smoke_test=a.smoke_test,
    )
