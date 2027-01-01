"""Spatial perturbation robustness evaluation for Task 1.

Tests each trained checkpoint under identical per-sample deterministic perturbations:
1. Local occlusion: continuous random box, continuous center box, and scattered 14x14 patches (10%-60%).
2. Spatial permutation: patch shuffling on 2x2, 4x4, 8x8, and 14x14 grids.
3. Geometric transforms: rotation (±15°, ±30°, ±45°, ±90°) and translation (10%, 20%, 30%).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode

from shared.io_utils import ensure_dir, rel_path_str, save_json
from shared.seed import get_system_info, set_seed
from task1_cls_robustness.src.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGENETTE_DIR_NAME,
    load_imagenette_datasets,
)
from task1_cls_robustness.src.models import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task1_cls_robustness" / "splits" / "imagenette_20pct_seed42.json"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task1" / "checkpoints"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "task1_cls_robustness" / "results" / "robustness.json"
DEFAULT_DEMO_NPZ = PROJECT_ROOT / "outputs" / "task1" / "robustness" / "perturbation_examples.npz"


def _sample_rng(seed: int, sample_idx: int, salt: int) -> np.random.Generator:
    return np.random.default_rng([seed, sample_idx, salt])


def apply_occlusion_box_random(images: torch.Tensor, sample_indices: list[int], ratio: float, seed: int) -> torch.Tensor:
    """Zero out (ImageNet mean in normalized space) a single square block of area=ratio."""
    if ratio <= 0.0:
        return images
    out = images.clone()
    _, _, h, w = out.shape
    side_h = max(1, min(h, int(round(h * math.sqrt(ratio)))))
    side_w = max(1, min(w, int(round(w * math.sqrt(ratio)))))
    for b, idx in enumerate(sample_indices):
        rng = _sample_rng(seed, idx, salt=101 + int(round(ratio * 100)))
        top = int(rng.integers(0, h - side_h + 1))
        left = int(rng.integers(0, w - side_w + 1))
        out[b, :, top : top + side_h, left : left + side_w] = 0.0
    return out


def apply_occlusion_box_center(images: torch.Tensor, ratio: float) -> torch.Tensor:
    """Zero out a centered square block of area=ratio."""
    if ratio <= 0.0:
        return images
    out = images.clone()
    _, _, h, w = out.shape
    side_h = max(1, min(h, int(round(h * math.sqrt(ratio)))))
    side_w = max(1, min(w, int(round(w * math.sqrt(ratio)))))
    top = (h - side_h) // 2
    left = (w - side_w) // 2
    out[:, :, top : top + side_h, left : left + side_w] = 0.0
    return out


def apply_occlusion_patch_grid(
    images: torch.Tensor, sample_indices: list[int], ratio: float, seed: int, grid: int = 14
) -> torch.Tensor:
    """Mask random grid x grid patches (default 14x14 => 16x16 px matching ViT patches)."""
    if ratio <= 0.0:
        return images
    out = images.clone()
    _, _, h, w = out.shape
    ph, pw = h // grid, w // grid
    total_patches = grid * grid
    n_mask = min(total_patches, int(round(total_patches * ratio)))
    for b, idx in enumerate(sample_indices):
        rng = _sample_rng(seed, idx, salt=202 + int(round(ratio * 100)))
        chosen = rng.choice(total_patches, size=n_mask, replace=False)
        for p in chosen:
            r, c = divmod(int(p), grid)
            out[b, :, r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = 0.0
    return out


def apply_patch_shuffle(images: torch.Tensor, sample_indices: list[int], grid: int, seed: int) -> torch.Tensor:
    """Divide each image into grid x grid non-overlapping blocks and randomly permute them."""
    if grid <= 1:
        return images
    bsz, ch, h, w = images.shape
    if h % grid != 0 or w % grid != 0:
        raise ValueError(f"Image size ({h}, {w}) must be divisible by grid={grid}")
    ph, pw = h // grid, w // grid
    n_blocks = grid * grid
    # Shape: (B, C, grid, ph, grid, pw) -> (B, grid*grid, C, ph, pw)
    blocks = images.view(bsz, ch, grid, ph, grid, pw).permute(0, 2, 4, 1, 3, 5).reshape(bsz, n_blocks, ch, ph, pw)
    shuffled = torch.empty_like(blocks)
    for b, idx in enumerate(sample_indices):
        rng = _sample_rng(seed, idx, salt=303 + grid)
        perm = torch.from_numpy(rng.permutation(n_blocks)).to(images.device)
        shuffled[b] = blocks[b, perm]
    return shuffled.view(bsz, grid, grid, ch, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(bsz, ch, h, w)


def apply_rotation(images: torch.Tensor, angle: float) -> torch.Tensor:
    """Rotate normalized image batch by fixed angle (deg), filling borders with 0.0 (ImageNet mean)."""
    if angle == 0.0:
        return images
    return TF.rotate(images, angle=angle, interpolation=InterpolationMode.BILINEAR, fill=[0.0, 0.0, 0.0])


def apply_translation(images: torch.Tensor, sample_indices: list[int], shift_frac: float, seed: int) -> torch.Tensor:
    """Translate each image by ±shift_frac along X and Y (deterministic per-sample sign)."""
    if shift_frac <= 0.0:
        return images
    _, _, h, w = images.shape
    dx_mag = int(round(w * shift_frac))
    dy_mag = int(round(h * shift_frac))
    out = torch.empty_like(images)
    for b, idx in enumerate(sample_indices):
        rng = _sample_rng(seed, idx, salt=404 + int(round(shift_frac * 100)))
        sx = int(rng.choice([-1, 1]))
        sy = int(rng.choice([-1, 1]))
        out[b] = TF.affine(
            images[b],
            angle=0.0,
            translate=[sx * dx_mag, sy * dy_mag],
            scale=1.0,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=[0.0, 0.0, 0.0],
        )
    return out


def _denorm_to_uint8(tensor_chw: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, device=tensor_chw.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor_chw.device).view(3, 1, 1)
    img = (tensor_chw * std + mean).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def _export_perturbation_examples(val_ds: Any, seed: int, output_npz: Path) -> None:
    """Save 2 clean images and their perturbed views as uint8 arrays for downstream plotting."""
    ensure_dir(output_npz.parent)
    chosen_indices = [0, len(val_ds) // 2]
    imgs = torch.stack([val_ds[i][0] for i in chosen_indices], dim=0)
    labels = np.array([val_ds[i][1] for i in chosen_indices], dtype=np.int64)
    rel_paths = np.array([val_ds.samples[i][0] for i in chosen_indices])

    arrays: dict[str, Any] = {
        "indices": np.array(chosen_indices, dtype=np.int64),
        "labels": labels,
        "rel_paths": rel_paths,
        "clean": np.stack([_denorm_to_uint8(x) for x in imgs], axis=0),
        "occ_random_30": np.stack([_denorm_to_uint8(x) for x in apply_occlusion_box_random(imgs, chosen_indices, 0.3, seed)], axis=0),
        "occ_center_30": np.stack([_denorm_to_uint8(x) for x in apply_occlusion_box_center(imgs, 0.3)], axis=0),
        "occ_patch_30": np.stack([_denorm_to_uint8(x) for x in apply_occlusion_patch_grid(imgs, chosen_indices, 0.3, seed)], axis=0),
        "shuffle_4x4": np.stack([_denorm_to_uint8(x) for x in apply_patch_shuffle(imgs, chosen_indices, 4, seed)], axis=0),
        "shuffle_8x8": np.stack([_denorm_to_uint8(x) for x in apply_patch_shuffle(imgs, chosen_indices, 8, seed)], axis=0),
        "rotate_30": np.stack([_denorm_to_uint8(x) for x in apply_rotation(imgs, 30.0)], axis=0),
        "translate_20": np.stack([_denorm_to_uint8(x) for x in apply_translation(imgs, chosen_indices, 0.2, seed)], axis=0),
    }
    np.savez_compressed(output_npz, **arrays)


@torch.inference_mode()
def _eval_under_perturbation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    perturb_fn: Any,
    max_batches: int = 0,
) -> float:
    model.eval()
    correct = 0
    total = 0
    offset = 0
    for step, (images, targets) in enumerate(val_loader):
        if max_batches > 0 and step >= max_batches:
            break
        bsz = targets.size(0)
        sample_indices = list(range(offset, offset + bsz))
        offset += bsz

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        images = perturb_fn(images, sample_indices)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            logits = model(images)
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total += bsz
    return round(100.0 * correct / max(1, total), 4)


def _format_metric(acc: float, clean_acc: float) -> dict[str, float]:
    return {
        "top1_acc": acc,
        "abs_drop": round(clean_acc - acc, 4),
        "rel_retention": round(acc / max(clean_acc, 1e-6), 4),
    }


def run_robustness(
    runs: list[str] | None = None,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    checkpoint_dir: str | Path = DEFAULT_CKPT_DIR,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    demo_npz: str | Path = DEFAULT_DEMO_NPZ,
    batch_size: int = 128,
    num_workers: int = 4,
    seed: int = 42,
    max_batches: int = 0,
) -> dict[str, Any]:
    """Evaluate selected checkpoints across all spatial perturbation benchmarks."""
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)

    ckpt_root = Path(checkpoint_dir)
    if not runs:
        candidates = [
            "resnet18_100pct_finetune",
            "vit_small_100pct_finetune",
            "resnet18_100pct_scratch",
            "vit_small_100pct_scratch",
        ]
        runs = [r for r in candidates if (ckpt_root / r / "best.pt").is_file()]
        if not runs:
            raise FileNotFoundError(f"No trained checkpoints found under {ckpt_root}")

    dataset_dir = Path(data_root) / IMAGENETTE_DIR_NAME
    _, _, val_ds, _ = load_imagenette_datasets(
        dataset_dir=dataset_dir, split_path=split_path, data_fraction="100pct", aug_mode="finetune", img_size=224
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    _export_perturbation_examples(val_ds, seed=seed, output_npz=Path(demo_npz))

    occlusion_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    shuffle_grids = [2, 4, 8, 14]
    rot_angles = [-90, -45, -30, -15, 15, 30, 45, 90]
    trans_fracs = [0.1, 0.2, 0.3]

    payload: dict[str, Any] = {
        "system_info": get_system_info(),
        "seed": seed,
        "num_val": len(val_ds) if max_batches <= 0 else min(len(val_ds), max_batches * batch_size),
        "perturbation_examples_npz": rel_path_str(demo_npz, PROJECT_ROOT),
        "runs": {},
    }

    for run_name in runs:
        ckpt_path = ckpt_root / run_name / "best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint missing for run {run_name!r}: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model_name = ckpt["model_name"]
        model, spec = build_model(model_name, num_classes=10, pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device).eval()

        print(f"\n[Robustness] Evaluating {run_name} ({spec['display_name']}) ...")
        clean_acc = _eval_under_perturbation(
            model, val_loader, device, amp_enabled, amp_dtype, lambda x, idx: x, max_batches=max_batches
        )
        print(f"  Clean Top-1: {clean_acc:.2f}%")

        occ_random: dict[str, Any] = {}
        occ_center: dict[str, Any] = {}
        occ_patch: dict[str, Any] = {}
        for r in occlusion_ratios:
            key = f"{int(round(r * 100))}pct"
            acc_r = _eval_under_perturbation(
                model, val_loader, device, amp_enabled, amp_dtype,
                lambda x, idx, rr=r: apply_occlusion_box_random(x, idx, rr, seed), max_batches=max_batches
            )
            acc_c = _eval_under_perturbation(
                model, val_loader, device, amp_enabled, amp_dtype,
                lambda x, idx, rr=r: apply_occlusion_box_center(x, rr), max_batches=max_batches
            )
            acc_p = _eval_under_perturbation(
                model, val_loader, device, amp_enabled, amp_dtype,
                lambda x, idx, rr=r: apply_occlusion_patch_grid(x, idx, rr, seed, grid=14), max_batches=max_batches
            )
            occ_random[key] = _format_metric(acc_r, clean_acc)
            occ_center[key] = _format_metric(acc_c, clean_acc)
            occ_patch[key] = _format_metric(acc_p, clean_acc)
            print(f"  Occlusion {key:>5s} | random={acc_r:5.2f}% | center={acc_c:5.2f}% | patch14={acc_p:5.2f}%")

        shuffle_res: dict[str, Any] = {}
        for g in shuffle_grids:
            key = f"{g}x{g}"
            acc_s = _eval_under_perturbation(
                model, val_loader, device, amp_enabled, amp_dtype,
                lambda x, idx, gg=g: apply_patch_shuffle(x, idx, gg, seed), max_batches=max_batches
            )
            shuffle_res[key] = _format_metric(acc_s, clean_acc)
            print(f"  Shuffle   {key:>5s} | top1={acc_s:5.2f}% (drop={clean_acc - acc_s:5.2f}%)")

        rot_signed: dict[str, Any] = {}
        for ang in rot_angles:
            acc_a = _eval_under_perturbation(
                model, val_loader, device, amp_enabled, amp_dtype,
                lambda x, idx, aa=float(ang): apply_rotation(x, aa), max_batches=max_batches
            )
            rot_signed[str(ang)] = _format_metric(acc_a, clean_acc)

        rot_sym: dict[str, Any] = {}
        for mag in [15, 30, 45, 90]:
            avg_acc = round(0.5 * (rot_signed[str(-mag)]["top1_acc"] + rot_signed[str(mag)]["top1_acc"]), 4)
            rot_sym[f"pm{mag}deg"] = _format_metric(avg_acc, clean_acc)
            print(f"  Rotation ±{mag:2d}deg | top1={avg_acc:5.2f}% (drop={clean_acc - avg_acc:5.2f}%)")

        trans_res: dict[str, Any] = {}
        for frac in trans_fracs:
            key = f"{int(round(frac * 100))}pct"
            acc_t = _eval_under_perturbation(
                model, val_loader, device, amp_enabled, amp_dtype,
                lambda x, idx, ff=frac: apply_translation(x, idx, ff, seed), max_batches=max_batches
            )
            trans_res[key] = _format_metric(acc_t, clean_acc)
            print(f"  Translate {key:>5s} | top1={acc_t:5.2f}% (drop={clean_acc - acc_t:5.2f}%)")

        payload["runs"][run_name] = {
            "model": model_name,
            "display_name": spec["display_name"],
            "clean_top1": clean_acc,
            "occlusion_box_random": occ_random,
            "occlusion_box_center": occ_center,
            "occlusion_patch_14x14": occ_patch,
            "patch_shuffle": shuffle_res,
            "rotation_signed": rot_signed,
            "rotation_symmetric": rot_sym,
            "translation": trans_res,
        }

    save_json(payload, output_path)
    print(f"\n[Robustness] Saved robustness metrics -> {output_path}")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate spatial perturbation robustness (Task 1)")
    p.add_argument("--runs", nargs="+", default=None, help="Run names under checkpoint_dir to evaluate")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_PATH))
    p.add_argument("--demo-npz", type=str, default=str(DEFAULT_DEMO_NPZ))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-batches", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_robustness(
        runs=args.runs,
        data_root=args.data_root,
        split_path=args.split_path,
        checkpoint_dir=args.checkpoint_dir,
        output_path=args.output,
        demo_npz=args.demo_npz,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        max_batches=args.max_batches,
    )
