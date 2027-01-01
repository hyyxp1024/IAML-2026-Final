"""Zero-shot SAM (Segment Anything Model) prompt comparison on the 500-image COCO person val subset.

Compares three prompt modes on identical validation images:
1. single_point: 1 positive interior point per person (maximum distance-transform interior point)
2. pos_neg_points: 3 positive interior points + 2 negative boundary-exterior points per person
3. bounding_box: tight person bounding box prompt
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

from shared.amp_utils import get_amp_config
from shared.io_utils import ensure_dir, load_json, rel_path_str, save_json
from shared.seed import get_system_info, set_seed
from task4_seg_keypoint.src.data import decode_person_union_mask, decode_single_person_mask
from task4_seg_keypoint.src.train_seg import compute_seg_metrics_from_masks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "coco2017_person"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task4_seg_keypoint" / "splits" / "coco_person_2000_500_seed42.json"
DEFAULT_RESULTS_JSON = PROJECT_ROOT / "task4_seg_keypoint" / "results" / "seg" / "sam_results.json"
DEFAULT_EXAMPLES_NPZ = PROJECT_ROOT / "outputs" / "task4" / "seg" / "sam_examples.npz"


def _sample_interior_points(mask: np.ndarray, n_pos: int = 1) -> list[list[float]]:
    """Sample deterministic interior foreground points via Euclidean distance transform."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        h, w = mask.shape
        return [[w * 0.5, h * 0.5]] * n_pos
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    pts: list[list[float]] = []
    work = dist.copy()
    for _ in range(n_pos):
        flat_idx = int(np.argmax(work))
        py, px = divmod(flat_idx, mask.shape[1])
        pts.append([float(px), float(py)])
        # Suppress neighborhood around chosen point to spread multi-point prompts across the person
        r = max(8, int(round(float(dist[py, px]) * 0.8)))
        cv2.circle(work, (px, py), r, 0.0, thickness=-1)
        if work.max() <= 0:
            work = dist.copy()
    return pts


def _sample_exterior_negative_points(mask: np.ndarray, bbox: list[float], n_neg: int = 2) -> list[list[float]]:
    """Sample deterministic negative background points inside the expanded bbox ring around the person."""
    h, w = mask.shape
    x, y, bw, bh = bbox
    x1 = max(0, int(x - 0.1 * bw))
    y1 = max(0, int(y - 0.1 * bh))
    x2 = min(w, int(x + 1.1 * bw))
    y2 = min(h, int(y + 1.1 * bh))

    roi_bg = np.zeros_like(mask, dtype=np.uint8)
    roi_bg[y1:y2, x1:x2] = 1
    roi_bg[mask > 0] = 0

    ys, xs = np.where(roi_bg > 0)
    if len(ys) == 0:
        return [[float(x1), float(y1)], [float(max(0, x2 - 1)), float(max(0, y2 - 1))] ][:n_neg]
    # Pick spread-out background points along sorted coordinates
    idxs = np.linspace(0, len(ys) - 1, n_neg + 2, dtype=int)[1:-1]
    return [[float(xs[i]), float(ys[i])] for i in idxs]


@torch.inference_mode()
def _predict_sam_from_embeddings(
    model: SamModel,
    processor: SamProcessor,
    image_embeddings: torch.Tensor,
    orig_sizes: torch.Tensor,
    reshaped_sizes: torch.Tensor,
    h: int,
    w: int,
    persons: list[dict[str, Any]],
    person_masks: list[np.ndarray],
    prompt_mode: str,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> np.ndarray:
    """Decode union person mask for one prompt mode using precomputed image_embeddings."""
    union_pred = np.zeros((h, w), dtype=np.uint8)
    if not persons:
        return union_pred

    sy = float(reshaped_sizes[0, 0].item()) / max(1.0, float(orig_sizes[0, 0].item()))
    sx = float(reshaped_sizes[0, 1].item()) / max(1.0, float(orig_sizes[0, 1].item()))

    for p, p_mask in zip(persons, person_masks):
        x, y, bw, bh = p["bbox"]
        box_xyxy = [float(x), float(y), float(x + bw), float(y + bh)]

        input_points = None
        input_labels = None
        input_boxes = None

        if prompt_mode == "single_point":
            pts = _sample_interior_points(p_mask, n_pos=1)
            pts_scaled = [[px * sx, py * sy] for px, py in pts]
            input_points = torch.tensor([[pts_scaled]], dtype=torch.float32, device=device)
            input_labels = torch.tensor([[[1]]], dtype=torch.int64, device=device)
        elif prompt_mode == "pos_neg_points":
            pos_pts = _sample_interior_points(p_mask, n_pos=3)
            neg_pts = _sample_exterior_negative_points(p_mask, p["bbox"], n_neg=2)
            pts = pos_pts + neg_pts
            lbls = [1] * len(pos_pts) + [0] * len(neg_pts)
            pts_scaled = [[px * sx, py * sy] for px, py in pts]
            input_points = torch.tensor([[pts_scaled]], dtype=torch.float32, device=device)
            input_labels = torch.tensor([[lbls]], dtype=torch.int64, device=device)
        elif prompt_mode == "bounding_box":
            b_scaled = [box_xyxy[0] * sx, box_xyxy[1] * sy, box_xyxy[2] * sx, box_xyxy[3] * sy]
            input_boxes = torch.tensor([[b_scaled]], dtype=torch.float32, device=device)
        else:
            raise ValueError(f"Unknown SAM prompt_mode: {prompt_mode!r}")

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            outputs = model(
                image_embeddings=image_embeddings,
                input_points=input_points,
                input_labels=input_labels,
                input_boxes=input_boxes,
                multimask_output=True,
            )
        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.float().cpu(),
            orig_sizes.cpu(),
            reshaped_sizes.cpu(),
        )[0]  # (1, 3, H, W)
        iou_scores = outputs.iou_scores.float().cpu().squeeze()  # (3,)
        best_idx = int(torch.argmax(iou_scores).item())
        pred_p = (masks[0, best_idx].numpy() > 0).astype(np.uint8)
        union_pred = np.maximum(union_pred, pred_p)

    return union_pred


def run_sam_evaluation(
    model_id: str = "facebook/sam-vit-base",
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    output_json: str | Path = DEFAULT_RESULTS_JSON,
    examples_npz: str | Path = DEFAULT_EXAMPLES_NPZ,
    eval_size: int = 256,
    seed: int = 42,
    use_amp: bool = True,
    max_images: int = 0,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, _ = get_amp_config(device, use_amp=use_amp)

    print(f"\n[Task4 SAM] Loading zero-shot {model_id} on {device} (amp={amp_dtype}) ...")
    processor = SamProcessor.from_pretrained(model_id)
    model = SamModel.from_pretrained(model_id).to(device).eval()

    manifest = load_json(split_path)
    val_records = manifest["val"][:max_images] if max_images > 0 else manifest["val"]
    images_root = Path(data_root) / "images"

    prompt_modes = ["single_point", "pos_neg_points", "bounding_box"]
    preds_by_mode: dict[str, list[np.ndarray]] = {m: [] for m in prompt_modes}
    gts_256: list[np.ndarray] = []
    enc_ms_all: list[float] = []
    dec_ms_by_mode: dict[str, list[float]] = {m: [] for m in prompt_modes}
    total_ms_by_mode: dict[str, list[float]] = {m: [] for m in prompt_modes}
    saved_examples: dict[str, list[np.ndarray]] = {m: [] for m in prompt_modes}
    ex_rgbs: list[np.ndarray] = []
    ex_gts: list[np.ndarray] = []

    print(f"[Task4 SAM] Encoding {len(val_records)} images once each and evaluating 3 prompt modes ...")
    t_all = time.perf_counter()

    with torch.inference_mode():
        for idx, rec in enumerate(val_records):
            img_path = images_root / rec["split"] / rec["file_name"]
            with Image.open(img_path) as im:
                img_pil = im.convert("RGB")
            w, h = img_pil.size
            seg_persons = rec.get("seg_persons", rec.get("persons", []))
            gt_mask = decode_person_union_mask(
                seg_persons,
                rec["height"],
                rec["width"],
                crowd_segmentations=rec.get("crowd_segmentations"),
            )
            gt_r = cv2.resize(gt_mask, (eval_size, eval_size), interpolation=cv2.INTER_NEAREST)
            gts_256.append(gt_r)

            if idx < 6:
                rgb_r = cv2.resize(np.asarray(img_pil, dtype=np.uint8), (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
                ex_rgbs.append(rgb_r)
                ex_gts.append(gt_r)

            person_masks = [decode_single_person_mask(p, h, w) for p in seg_persons]

            if seg_persons:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_enc0 = time.perf_counter()
                base_inputs = processor(images=img_pil, return_tensors="pt")
                pixel_values = base_inputs["pixel_values"].to(device, non_blocking=True)
                orig_sizes = base_inputs["original_sizes"]
                reshaped_sizes = base_inputs["reshaped_input_sizes"]
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                    image_embeddings = model.get_image_embeddings(pixel_values)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                enc_ms = (time.perf_counter() - t_enc0) * 1000.0
            else:
                image_embeddings = None
                orig_sizes = None
                reshaped_sizes = None
                enc_ms = 0.0
            enc_ms_all.append(enc_ms)

            for mode in prompt_modes:
                if seg_persons and image_embeddings is not None and orig_sizes is not None and reshaped_sizes is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_dec0 = time.perf_counter()
                    pred_mask = _predict_sam_from_embeddings(
                        model,
                        processor,
                        image_embeddings,
                        orig_sizes,
                        reshaped_sizes,
                        h,
                        w,
                        seg_persons,
                        person_masks,
                        mode,
                        device,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
                else:
                    pred_mask = np.zeros((h, w), dtype=np.uint8)
                    dec_ms = 0.0

                dec_ms_by_mode[mode].append(dec_ms)
                total_ms_by_mode[mode].append(enc_ms + dec_ms)
                pred_r = cv2.resize(pred_mask, (eval_size, eval_size), interpolation=cv2.INTER_NEAREST)
                preds_by_mode[mode].append(pred_r)
                if idx < 6:
                    saved_examples[mode].append(pred_r)

            if (idx + 1) % 100 == 0 or (idx + 1) == len(val_records):
                print(f"  Processed {idx + 1:3d}/{len(val_records)} images ({time.perf_counter() - t_all:.1f}s)")

    results_by_mode: dict[str, Any] = {}
    for mode in prompt_modes:
        m = compute_seg_metrics_from_masks(preds_by_mode[mode], gts_256)
        m["encoder_ms_per_img"] = round(float(statistics.mean(enc_ms_all)), 2) if enc_ms_all else 0.0
        m["decoder_ms_per_img"] = round(float(statistics.mean(dec_ms_by_mode[mode])), 2) if dec_ms_by_mode[mode] else 0.0
        m["inference_ms_per_img"] = round(float(statistics.mean(total_ms_by_mode[mode])), 2) if total_ms_by_mode[mode] else 0.0
        results_by_mode[mode] = m
        print(
            f"  SAM ({mode:14s}) | mIoU={m['mIoU']:5.2f}% Dice={m['dice']:5.2f}% "
            f"BF1={m['boundary_f1']:5.2f}% | {m['inference_ms_per_img']:.1f} ms/img "
            f"(enc {m['encoder_ms_per_img']:.1f} + dec {m['decoder_ms_per_img']:.1f})"
        )

    if ex_rgbs:
        ensure_dir(Path(examples_npz).parent)
        np.savez_compressed(
            examples_npz,
            rgb_uint8=np.stack(ex_rgbs, axis=0),
            gt_mask=np.stack(ex_gts, axis=0),
            **{f"pred_{m}": np.stack(saved_examples[m], axis=0) for m in prompt_modes},
        )

    payload = {
        "system_info": get_system_info(),
        "model_id": model_id,
        "amp_dtype": str(amp_dtype) if amp_enabled else "fp32",
        "eval_size": eval_size,
        "num_val_images": len(val_records),
        "uses_all_noncrowd_seg_persons": True,
        "examples_npz": rel_path_str(examples_npz, PROJECT_ROOT),
        "prompt_modes": results_by_mode,
    }
    save_json(payload, output_json)
    print(f"[Task4 SAM] Saved results -> {output_json}")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate zero-shot SAM prompt modes on COCO person val (Task 4)")
    p.add_argument("--model-id", type=str, default="facebook/sam-vit-base")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--output-json", type=str, default=str(DEFAULT_RESULTS_JSON))
    p.add_argument("--examples-npz", type=str, default=str(DEFAULT_EXAMPLES_NPZ))
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--max-images", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_sam_evaluation(
        model_id=a.model_id,
        data_root=a.data_root,
        split_path=a.split_path,
        output_json=a.output_json,
        examples_npz=a.examples_npz,
        eval_size=a.eval_size,
        seed=a.seed,
        use_amp=not a.no_amp,
        max_images=a.max_images,
    )
