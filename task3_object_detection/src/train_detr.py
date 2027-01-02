"""Fine-tune and infer Transformer detector DETR (ResNet-50) on PASCAL VOC 2007.

Also exports all 100 Object Queries' spatial coordinates (cx, cy, w, h), predicted foreground
class, and foreground confidence across the VOC 2007 test set for query response analysis.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import DetrForObjectDetection, DetrImageProcessor

from shared.amp_utils import default_num_workers, get_amp_config
from shared.io_utils import ensure_dir, rel_path_str, save_csv, save_json
from shared.seed import get_system_info, make_generator, seed_worker, set_seed
from task3_object_detection.src.data import VOC_CLASSES, VOCCocoDetectionDataset
from task3_object_detection.src.evaluate import evaluate_coco_preds_list

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COCO_DIR = PROJECT_ROOT / "data" / "voc2007" / "coco_annotations"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task3" / "checkpoints" / "detr"
DEFAULT_PRED_DIR = PROJECT_ROOT / "outputs" / "task3" / "predictions"
DEFAULT_QUERY_NPZ = PROJECT_ROOT / "outputs" / "task3" / "detr_queries" / "query_stats.npz"
DEFAULT_RES_DIR = PROJECT_ROOT / "task3_object_detection" / "results" / "train" / "detr"


class DetrCollator:
    """Picklable collator formatting PIL images and COCO annotations via DetrImageProcessor."""

    def __init__(self, processor: DetrImageProcessor, is_train: bool = True) -> None:
        self.processor = processor
        self.is_train = is_train

    def __call__(self, batch: list[tuple[Any, dict[str, Any]]]) -> dict[str, Any]:
        images = [b[0] for b in batch]
        targets = [b[1] for b in batch]
        if self.is_train:
            anns = [{"image_id": t["image_id"], "annotations": t["annotations"]} for t in targets]
            encoding = self.processor(images=images, annotations=anns, return_tensors="pt")
            return {
                "pixel_values": encoding["pixel_values"],
                "pixel_mask": encoding["pixel_mask"],
                "labels": encoding["labels"],
            }
        encoding = self.processor(images=images, return_tensors="pt")
        return {
            "pixel_values": encoding["pixel_values"],
            "pixel_mask": encoding["pixel_mask"],
            "image_ids": [int(t["image_id"]) for t in targets],
            "orig_sizes": [t["orig_size"] for t in targets],
        }


def _detr_train_loss(
    model: DetrForObjectDetection,
    pixel_values: torch.Tensor,
    pixel_mask: torch.Tensor,
    labels: list[dict[str, Any]],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Run DETR backbone+Transformer under native AMP while keeping heads & Hungarian matcher in FP32.

    Running the ResNet-50 backbone and Transformer encoder/decoder in FP16/BF16 accelerates T4
    training by ~2.5-3.5x while avoiding PyTorch CUDA `cdist` Half errors and Hungarian matching
    instability inside the loss.
    """
    if amp_enabled and hasattr(model, "loss_function"):
        try:
            with torch.amp.autocast(device_type=device.type, enabled=True, dtype=amp_dtype):
                base_out = model.model(pixel_values=pixel_values, pixel_mask=pixel_mask)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                seq_out = base_out[0].float()
                logits = model.class_labels_classifier(seq_out)
                pred_boxes = model.bbox_predictor(seq_out).sigmoid()
                outputs_class, outputs_coord = None, None
                if getattr(model.config, "auxiliary_loss", False):
                    inter = base_out.intermediate_hidden_states.float()
                    outputs_class = model.class_labels_classifier(inter)
                    outputs_coord = model.bbox_predictor(inter).sigmoid()
                loss, _, _ = model.loss_function(
                    logits, labels, model.device, pred_boxes, model.config, outputs_class, outputs_coord
                )
                return loss
        except (TypeError, AttributeError):
            pass
    return model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels).loss


def _effective_target_sizes(
    orig_sizes: list[tuple[int, int]], pixel_mask: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute padded-canvas target sizes & per-image unpadding scales from pixel_mask.

    DetrImageProcessor pads mixed-aspect batches to (H_pad, W_pad) and normalizes GT boxes
    relative to (H_pad, W_pad). Rescaling target_sizes by (H_pad / valid_h, W_pad / valid_w)
    recovers exact original-image pixel coordinates, and scaling pred_boxes cxcywh by
    (W_pad / valid_w, H_pad / valid_h) aligns exported query stats to the unpadded [0, 1] image.
    """
    h_pad = float(pixel_mask.shape[-2])
    w_pad = float(pixel_mask.shape[-1])
    valid_h = pixel_mask[:, :, 0].sum(dim=1).to(device=device, dtype=torch.float32).clamp(min=1.0)
    valid_w = pixel_mask[:, 0, :].sum(dim=1).to(device=device, dtype=torch.float32).clamp(min=1.0)
    scale_h = h_pad / valid_h  # (B,) >= 1.0
    scale_w = w_pad / valid_w  # (B,) >= 1.0
    orig_t = torch.tensor(orig_sizes, device=device, dtype=torch.float32)  # (B, 2) [orig_h, orig_w]
    eff_sizes = torch.stack([orig_t[:, 0] * scale_h, orig_t[:, 1] * scale_w], dim=1)
    return eff_sizes, scale_w, scale_h


@torch.inference_mode()
def _collect_detr_predictions(
    model: DetrForObjectDetection,
    processor: DetrImageProcessor,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
    use_amp: bool = True,
) -> tuple[list[dict[str, Any]], list[int]]:
    model.eval()
    amp_enabled, amp_dtype, _ = get_amp_config(device, use_amp=use_amp)
    coco_preds: list[dict[str, Any]] = []
    seen_ids: list[int] = []
    for step, batch in enumerate(loader):
        if max_batches > 0 and step >= max_batches:
            break
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        pixel_mask = batch["pixel_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        outputs.logits = outputs.logits.float()
        outputs.pred_boxes = outputs.pred_boxes.float()
        target_sizes, _, _ = _effective_target_sizes(batch["orig_sizes"], pixel_mask, device)
        processed = processor.post_process_object_detection(outputs, threshold=0.001, target_sizes=target_sizes)
        for res, img_id, (orig_h, orig_w) in zip(processed, batch["image_ids"], batch["orig_sizes"]):
            seen_ids.append(int(img_id))
            boxes = res["boxes"].float().cpu().tolist()
            scores = res["scores"].float().cpu().tolist()
            labels = res["labels"].cpu().tolist()
            for b, s, l in zip(boxes, scores, labels):
                x1 = max(0.0, min(float(orig_w), b[0]))
                y1 = max(0.0, min(float(orig_h), b[1]))
                x2 = max(0.0, min(float(orig_w), b[2]))
                y2 = max(0.0, min(float(orig_h), b[3]))
                if x2 <= x1 or y2 <= y1:
                    continue
                coco_preds.append(
                    {
                        "image_id": int(img_id),
                        "category_id": int(l) + 1,
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(s), 5),
                    }
                )
    return coco_preds, seen_ids


@torch.inference_mode()
def export_detr_predictions_and_queries(
    model: DetrForObjectDetection,
    processor: DetrImageProcessor,
    test_loader: DataLoader,
    device: torch.device,
    coco_out: Path,
    query_npz: Path,
    max_batches: int = 0,
    use_amp: bool = True,
) -> list[dict[str, Any]]:
    """Export NMS-free DETR COCO predictions and raw 100-query spatial/confidence statistics."""
    model.eval()
    amp_enabled, amp_dtype, _ = get_amp_config(device, use_amp=use_amp)
    coco_preds: list[dict[str, Any]] = []
    all_img_ids: list[int] = []
    all_boxes_norm: list[np.ndarray] = []  # (B, 100, 4) cx,cy,w,h in [0,1]
    all_fg_scores: list[np.ndarray] = []  # (B, 100)
    all_fg_labels: list[np.ndarray] = []  # (B, 100) 0..19

    for step, batch in enumerate(test_loader):
        if max_batches > 0 and step >= max_batches:
            break
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        pixel_mask = batch["pixel_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        outputs.logits = outputs.logits.float()
        outputs.pred_boxes = outputs.pred_boxes.float()

        # Raw query statistics: logits shape (B, 100, num_labels + 1); last index is 'no-object'
        probs = outputs.logits.float().softmax(dim=-1)
        fg_probs = probs[:, :, :-1]  # (B, 100, 20)
        max_fg_scores, max_fg_labels = fg_probs.max(dim=-1)

        target_sizes, scale_w, scale_h = _effective_target_sizes(batch["orig_sizes"], pixel_mask, device)

        # Un-pad normalized pred_boxes back to each image's unpadded [0, 1] coordinate frame
        unpad_scale = torch.stack([scale_w, scale_h, scale_w, scale_h], dim=-1).unsqueeze(1)  # (B, 1, 4)
        boxes_unpadded = (outputs.pred_boxes.float() * unpad_scale).clamp(0.0, 1.0)

        all_img_ids.extend(batch["image_ids"])
        all_boxes_norm.append(boxes_unpadded.cpu().numpy())
        all_fg_scores.append(max_fg_scores.cpu().numpy())
        all_fg_labels.append(max_fg_labels.cpu().numpy().astype(np.int64))

        processed = processor.post_process_object_detection(outputs, threshold=0.001, target_sizes=target_sizes)
        for res, img_id, (orig_h, orig_w) in zip(processed, batch["image_ids"], batch["orig_sizes"]):
            boxes = res["boxes"].float().cpu().tolist()
            scores = res["scores"].float().cpu().tolist()
            labels = res["labels"].cpu().tolist()
            for b, s, l in zip(boxes, scores, labels):
                x1 = max(0.0, min(float(orig_w), b[0]))
                y1 = max(0.0, min(float(orig_h), b[1]))
                x2 = max(0.0, min(float(orig_w), b[2]))
                y2 = max(0.0, min(float(orig_h), b[3]))
                if x2 <= x1 or y2 <= y1:
                    continue
                coco_preds.append(
                    {
                        "image_id": int(img_id),
                        "category_id": int(l) + 1,  # 1..20
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(s), 5),
                    }
                )

    save_json(coco_preds, coco_out, indent=None)
    ensure_dir(query_npz.parent)
    np.savez_compressed(
        query_npz,
        image_ids=np.array(all_img_ids, dtype=np.int64),
        pred_boxes_cxcywh=np.concatenate(all_boxes_norm, axis=0).astype(np.float32),
        fg_scores=np.concatenate(all_fg_scores, axis=0).astype(np.float32),
        fg_labels=np.concatenate(all_fg_labels, axis=0).astype(np.int64),
    )
    return coco_preds


def train_detr(
    coco_dir: str | Path = DEFAULT_COCO_DIR,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
    query_npz: str | Path = DEFAULT_QUERY_NPZ,
    res_dir: str | Path = DEFAULT_RES_DIR,
    model_id: str = "facebook/detr-resnet-50",
    epochs: int = 20,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 1e-4,
    lr_backbone: float = 1e-5,
    weight_decay: float = 1e-4,
    num_workers: int = 4,
    seed: int = 42,
    use_amp: bool = True,
    resume: bool = True,
    smoke_test: bool = False,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)
    # VOC2007 batches have variable padded (H, W) shapes; disable cuDNN autotuner overhead
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, need_scaler = get_amp_config(device, use_amp=use_amp)

    coco_dir_p = Path(coco_dir)
    id2label = {i: name for i, name in enumerate(VOC_CLASSES)}
    label2id = {name: i for i, name in enumerate(VOC_CLASSES)}

    processor = DetrImageProcessor.from_pretrained(model_id, size={"shortest_edge": 600, "longest_edge": 800})
    model = DetrForObjectDetection.from_pretrained(
        model_id,
        num_labels=len(VOC_CLASSES),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    train_json = coco_dir_p / "voc2007_train.json"
    val_json = coco_dir_p / "voc2007_val.json"
    test_json = coco_dir_p / "voc2007_test.json"

    train_ds = VOCCocoDetectionDataset(train_json, hflip_prob=0.5, return_pil=True)
    val_ds = VOCCocoDetectionDataset(val_json, hflip_prob=0.0, return_pil=True)
    test_ds = VOCCocoDetectionDataset(test_json, hflip_prob=0.0, return_pil=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=2 if smoke_test else batch_size,
        shuffle=True,
        num_workers=0 if smoke_test else num_workers,
        collate_fn=DetrCollator(processor, is_train=True),
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=2 if smoke_test else batch_size,
        shuffle=False,
        num_workers=0 if smoke_test else num_workers,
        collate_fn=DetrCollator(processor, is_train=False),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=2 if smoke_test else batch_size,
        shuffle=False,
        num_workers=0 if smoke_test else num_workers,
        collate_fn=DetrCollator(processor, is_train=False),
    )

    param_groups = [
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad], "lr": lr},
        {"params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad], "lr": lr_backbone},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)
    run_epochs = 1 if smoke_test else epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, run_epochs), eta_min=lr * 0.05)

    ckpt_dir_p = ensure_dir(ckpt_dir)
    pred_dir_p = ensure_dir(pred_dir)
    res_dir_p = ensure_dir(res_dir)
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
            f"[Task3 DETR] Resuming from epoch {start_epoch - 1}/{run_epochs} "
            f"(best_epoch={best_epoch}, best_val_mAP={best_val_map:.2f}%)"
        )

    print(
        f"\n[Task3 DETR] Training {model_id} on VOC2007 train={len(train_ds)} / val={len(val_ds)} "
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
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            if max_steps > 0 and step >= max_steps:
                break
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            pixel_mask = batch["pixel_mask"].to(device, non_blocking=True)
            labels = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in batch["labels"]]

            raw_loss = _detr_train_loss(
                model, pixel_values, pixel_mask, labels, device, amp_enabled=amp_enabled, amp_dtype=amp_dtype
            )
            loss = raw_loss / float(grad_accum)
            if need_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % grad_accum == 0 or (max_steps > 0 and step + 1 == max_steps) or (step + 1 == len(train_loader)):
                if need_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(loss.item()) * float(grad_accum)
            n_steps += 1

        scheduler.step()

        # Select best checkpoint strictly on held-out val split (matching YOLOv8s & Faster R-CNN)
        val_preds, val_img_ids = _collect_detr_predictions(
            model, processor, val_loader, device, max_batches=2 if smoke_test else 0, use_amp=use_amp
        )
        val_m = evaluate_coco_preds_list(val_json, val_preds, img_ids=val_img_ids if smoke_test else None)

        ep_sec = time.perf_counter() - t_ep
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
        row = {
            "epoch": epoch,
            "lr_transformer": round(optimizer.param_groups[0]["lr"], 8),
            "lr_backbone": round(optimizer.param_groups[1]["lr"], 8),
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
            model.save_pretrained(ckpt_dir_p)
            processor.save_pretrained(ckpt_dir_p)
        marker = " *" if is_best else ""
        print(
            f"  Epoch {epoch:02d}/{run_epochs:02d} | lr={row['lr_transformer']:.2e} | loss={row['train_loss']:.4f} "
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

    # Reload best val checkpoint for single final test evaluation
    model = DetrForObjectDetection.from_pretrained(ckpt_dir_p).to(device)

    print(f"[Task3 DETR] Exporting VOC2007 test predictions & 100 Object Queries from best val epoch={best_epoch} ...")
    coco_out = pred_dir_p / "detr_test_coco.json"
    preds = export_detr_predictions_and_queries(
        model,
        processor,
        test_loader,
        device,
        coco_out=coco_out,
        query_npz=Path(query_npz),
        max_batches=2 if smoke_test else 0,
        use_amp=use_amp,
    )
    if resume_ckpt.is_file():
        resume_ckpt.unlink()

    summary = {
        "model": "detr",
        "display_name": "DETR (ResNet-50)",
        "base_model": model_id,
        "epochs": run_epochs,
        "best_epoch": best_epoch,
        "best_val_mAP_50_95": best_val_map,
        "seed": seed,
        "model_selection_protocol": "val_split_best_checkpoint_single_test_eval",
        "amp_dtype": str(amp_dtype) if amp_enabled else "fp32",
        "final_train_loss": history[-1]["train_loss"] if history else 0.0,
        "total_train_time_sec": round(prior_elapsed_sec + (time.perf_counter() - t0_total), 2),
        "peak_train_vram_mb": max((r["peak_vram_mb"] for r in history), default=0.0),
        "num_test_predictions": len(preds),
        "checkpoint_dir": rel_path_str(ckpt_dir_p, PROJECT_ROOT),
        "coco_predictions": rel_path_str(coco_out, PROJECT_ROOT),
        "query_stats_npz": rel_path_str(query_npz, PROJECT_ROOT),
        "system_info": get_system_info(),
    }
    save_json(summary, res_dir_p / "summary.json")
    print(f"[Task3 DETR] Done -> {coco_out} ({len(preds)} boxes)")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DETR-ResNet50 on PASCAL VOC 2007 (Task 3)")
    p.add_argument("--coco-dir", type=str, default=str(DEFAULT_COCO_DIR))
    p.add_argument("--ckpt-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--pred-dir", type=str, default=str(DEFAULT_PRED_DIR))
    p.add_argument("--query-npz", type=str, default=str(DEFAULT_QUERY_NPZ))
    p.add_argument("--res-dir", type=str, default=str(DEFAULT_RES_DIR))
    p.add_argument("--model-id", type=str, default="facebook/detr-resnet-50")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    train_detr(
        coco_dir=a.coco_dir,
        ckpt_dir=a.ckpt_dir,
        pred_dir=a.pred_dir,
        query_npz=a.query_npz,
        res_dir=a.res_dir,
        model_id=a.model_id,
        epochs=a.epochs,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        lr=a.lr,
        lr_backbone=a.lr_backbone,
        num_workers=a.num_workers,
        seed=a.seed,
        use_amp=not a.no_amp,
        resume=not a.no_resume,
        smoke_test=a.smoke_test,
    )
