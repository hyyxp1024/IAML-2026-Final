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

from shared.amp_utils import default_num_workers, get_amp_config
from shared.io_utils import ensure_dir, rel_path_str, save_csv, save_json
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
def _collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    score_thresh: float = 0.001,
    nms_thresh: float = 0.5,
    detections_per_img: int = 300,
    max_batches: int = 0,
) -> tuple[list[dict[str, Any]], list[int]]:
    model.eval()
    amp_enabled, amp_dtype, _ = get_amp_config(device, use_amp=True)

    model.roi_heads.score_thresh = score_thresh
    model.roi_heads.nms_thresh = nms_thresh
    model.roi_heads.detections_per_img = detections_per_img

    preds: list[dict[str, Any]] = []
    seen_img_ids: list[int] = []
    for step, (images, targets) in enumerate(loader):
        if max_batches > 0 and step >= max_batches:
            break
        imgs_gpu = [im.to(device, non_blocking=True) for im in images]
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            outputs = model(imgs_gpu)
        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"].item())
            seen_img_ids.append(img_id)
            boxes = out["boxes"].float().cpu().tolist()
            scores = out["scores"].float().cpu().tolist()
            labels = out["labels"].cpu().tolist()
            for b, s, l in zip(boxes, scores, labels):
                x1, y1, x2, y2 = b
                preds.append(
                    {
                        "image_id": img_id,
                        "category_id": int(l),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(s), 5),
                    }
                )
    return preds, seen_img_ids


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
    coco_preds, _ = _collect_predictions(
        model, test_loader, device, score_thresh=0.001, nms_thresh=0.5, detections_per_img=300, max_batches=max_batches
    )
    save_json(coco_preds, coco_out, indent=None)

    if raw_out is not None:
        # Loose NMS export (nms=0.99, conf=0.05, max_det=1000) so NMS sweep does not saturate dense scenes
        raw_preds, _ = _collect_predictions(
            model, test_loader, device, score_thresh=0.05, nms_thresh=0.99, detections_per_img=1000, max_batches=max_batches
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
    resume: bool = True,
    smoke_test: bool = False,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)
    # VOC2007 batches have variable padded (H, W) shapes; disable cuDNN autotuner overhead
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, need_scaler = get_amp_config(device, use_amp=True)

    from task3_object_detection.src.evaluate import evaluate_coco_preds_list

    coco_dir_p = Path(coco_dir)
    train_json = coco_dir_p / "voc2007_train.json"
    val_json = coco_dir_p / "voc2007_val.json"
    test_json = coco_dir_p / "voc2007_test.json"

    train_ds = VOCCocoDetectionDataset(train_json, hflip_prob=0.5)
    val_ds = VOCCocoDetectionDataset(val_json, hflip_prob=0.0)
    test_ds = VOCCocoDetectionDataset(test_json, hflip_prob=0.0)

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
    val_loader = DataLoader(
        val_ds,
        batch_size=2 if smoke_test else batch_size,
        shuffle=False,
        num_workers=0 if smoke_test else num_workers,
        collate_fn=_collate_fn,
        pin_memory=(device.type == "cuda"),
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
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)
    run_epochs = 1 if smoke_test else epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, run_epochs), eta_min=lr * 0.05)

    ckpt_dir_p = ensure_dir(ckpt_dir)
    pred_dir_p = ensure_dir(pred_dir)
    res_dir_p = ensure_dir(res_dir)
    best_ckpt = ckpt_dir_p / "best.pt"
    last_ckpt = ckpt_dir_p / "last.pt"
    resume_ckpt = ckpt_dir_p / "resume_state.pt"

    history: list[dict[str, Any]] = []
    best_val_map = -1.0
    best_epoch = 0
    start_epoch = 1
    prior_elapsed_sec = 0.0

    if resume and (not smoke_test) and resume_ckpt.is_file():
        st = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        scheduler.load_state_dict(st["scheduler_state_dict"])
        if need_scaler and st.get("scaler_state_dict"):
            scaler.load_state_dict(st["scaler_state_dict"])
        history = list(st.get("history", []))
        best_val_map = float(st.get("best_val_map", -1.0))
        best_epoch = int(st.get("best_epoch", 0))
        start_epoch = int(st.get("epoch", 0)) + 1
        prior_elapsed_sec = float(st.get("elapsed_sec", 0.0))
        print(
            f"[Task3 FasterRCNN] Resuming from epoch {start_epoch - 1}/{run_epochs} "
            f"(best_epoch={best_epoch}, best_val_mAP={best_val_map:.2f}%)"
        )

    print(
        f"\n[Task3 FasterRCNN] Training on VOC2007 train={len(train_ds)} / val={len(val_ds)} "
        f"| epochs={run_epochs} | bs={batch_size}x{grad_accum} | amp={amp_dtype}"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0_total = time.perf_counter()
    max_steps = 2 if smoke_test else 0

    for epoch in range(start_epoch, run_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_steps = 0
        accum_count = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (images, targets) in enumerate(train_loader):
            if max_steps > 0 and step >= max_steps:
                break
            # Keep only non-empty targets inside the batch instead of dropping the whole batch
            valid_pairs = [(im, t) for im, t in zip(images, targets) if t["boxes"].numel() > 0]
            if not valid_pairs:
                continue
            imgs_gpu = [im.to(device, non_blocking=True) for im, _ in valid_pairs]
            tgts_gpu = [
                {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in t.items()}
                for _, t in valid_pairs
            ]

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                loss_dict = model(imgs_gpu, tgts_gpu)
                loss = sum(loss_dict.values()) / float(grad_accum)

            if need_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_count += 1
            loss_sum += float(loss.item()) * float(grad_accum)
            n_steps += 1

            if accum_count >= grad_accum:
                if need_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

        if accum_count > 0:
            if need_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        # Select checkpoint strictly on held-out val split (never touch test during training)
        val_preds, val_img_ids = _collect_predictions(
            model, val_loader, device, score_thresh=0.001, nms_thresh=0.5, detections_per_img=300, max_batches=2 if smoke_test else 0
        )
        val_m = evaluate_coco_preds_list(val_json, val_preds, img_ids=val_img_ids if smoke_test else None)

        ep_sec = time.perf_counter() - t_ep
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
        row = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_loss": round(loss_sum / max(1, n_steps), 5),
            "val_mAP_50": val_m["mAP_50"],
            "val_mAP_50_95": val_m["mAP_50_95"],
            "epoch_time_sec": round(ep_sec, 2),
            "peak_vram_mb": peak_vram,
        }
        history.append(row)
        save_csv(history, res_dir_p / "history.csv")

        is_best = val_m["mAP_50_95"] > best_val_map
        if is_best:
            best_val_map = val_m["mAP_50_95"]
            best_epoch = epoch
            torch.save(
                {"model": "faster_rcnn_r50_fpn_v2", "epoch": epoch, "val_mAP_50_95": best_val_map, "state_dict": model.state_dict()},
                best_ckpt,
            )
        marker = " *" if is_best else ""
        print(
            f"  Epoch {epoch:02d}/{run_epochs:02d} | lr={row['lr']:.2e} | loss={row['train_loss']:.4f} "
            f"| val mAP@0.5={row['val_mAP_50']:5.2f}% mAP@0.5:0.95={row['val_mAP_50_95']:5.2f}% ({ep_sec:.1f}s){marker}"
        )

        if not smoke_test:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if need_scaler else None,
                    "best_val_map": best_val_map,
                    "best_epoch": best_epoch,
                    "history": history,
                    "elapsed_sec": prior_elapsed_sec + (time.perf_counter() - t0_total),
                },
                resume_ckpt,
            )

    torch.save({"model": "faster_rcnn_r50_fpn_v2", "epoch": run_epochs, "state_dict": model.state_dict()}, last_ckpt)

    # Reload best val checkpoint for single final test evaluation
    best_state = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_state["state_dict"])

    print(f"[Task3 FasterRCNN] Exporting VOC2007 test predictions from best val epoch={best_epoch} ...")
    coco_out = pred_dir_p / "faster_rcnn_test_coco.json"
    raw_out = pred_dir_p / "faster_rcnn_test_raw.json"
    preds = export_predictions(model, test_loader, device, coco_out=coco_out, raw_out=raw_out, max_batches=2 if smoke_test else 0)
    if resume_ckpt.is_file():
        resume_ckpt.unlink()

    summary = {
        "model": "faster_rcnn",
        "display_name": "Faster R-CNN (ResNet50-FPN-v2)",
        "epochs": run_epochs,
        "best_epoch": best_epoch,
        "best_val_mAP_50_95": best_val_map,
        "seed": seed,
        "model_selection_protocol": "val_split_best_checkpoint_single_test_eval",
        "final_train_loss": history[-1]["train_loss"] if history else 0.0,
        "total_train_time_sec": round(prior_elapsed_sec + (time.perf_counter() - t0_total), 2),
        "peak_train_vram_mb": max((r["peak_vram_mb"] for r in history), default=0.0),
        "num_test_predictions": len(preds),
        "checkpoint": rel_path_str(best_ckpt, PROJECT_ROOT),
        "coco_predictions": rel_path_str(coco_out, PROJECT_ROOT),
        "raw_predictions": rel_path_str(raw_out, PROJECT_ROOT),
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
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-resume", action="store_true")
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
        resume=not a.no_resume,
        smoke_test=a.smoke_test,
    )
