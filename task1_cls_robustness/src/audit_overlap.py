"""Audit ImageNet-1k pretraining overlap on Imagenette val (seen 3791 vs unseen 134 ILSVRC2012_val).

Evaluates all trained Task 1 checkpoints (plus vit_small_100pct_finetune last.pt at Epoch 30 vs
best.pt at Epoch 2) on clean accuracy and key spatial perturbations stratified by:
  - all val (3,925 images)
  - IN1k-train-overlap subset (3,791 n*_*.JPEG images)
  - strictly-unseen subset (134 ILSVRC2012_val_*.JPEG images)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from shared.io_utils import save_json
from shared.seed import get_system_info, set_seed
from task1_cls_robustness.src.data import (
    IMAGENETTE_DIR_NAME,
    _scan_split_folder,
    audit_imagenet_pretrain_overlap,
    load_imagenette_datasets,
)
from task1_cls_robustness.src.models import build_model
from task1_cls_robustness.src.robustness import (
    apply_occlusion_box_random,
    apply_occlusion_patch_grid,
    apply_patch_shuffle,
    apply_rotation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task1_cls_robustness" / "splits" / "imagenette_20pct_seed42.json"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "task1" / "checkpoints"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "task1_cls_robustness" / "results" / "overlap_audit.json"


@torch.inference_mode()
def _eval_stratified_cached(
    model: nn.Module,
    val_imgs_fp16: torch.Tensor,
    val_tgts: torch.Tensor,
    is_unseen: torch.Tensor,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    perturb_fn: Any,
    batch_size: int = 128,
) -> dict[str, Any]:
    model.eval()
    cor_list: list[torch.Tensor] = []
    n_total = val_imgs_fp16.size(0)
    for offset in range(0, n_total, batch_size):
        end = min(offset + batch_size, n_total)
        idxs = list(range(offset, end))
        images = val_imgs_fp16[offset:end].to(device=device, dtype=torch.float32, non_blocking=True)
        targets = val_tgts[offset:end].to(device=device, non_blocking=True)
        images = perturb_fn(images, idxs)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            preds = model(images).argmax(dim=1)
        cor_list.append((preds == targets).cpu())

    cor = torch.cat(cor_list, dim=0)
    seen_mask = ~is_unseen
    all_acc = 100.0 * float(cor.float().mean().item())
    seen_acc = 100.0 * float(cor[seen_mask].float().mean().item())
    unseen_acc = 100.0 * float(cor[is_unseen].float().mean().item())
    return {
        "all_top1": round(all_acc, 4),
        "seen_in1k_train_top1": round(seen_acc, 4),
        "unseen_ilsvrc_val_top1": round(unseen_acc, 4),
        "unseen_correct": int(cor[is_unseen].sum().item()),
        "unseen_total": int(is_unseen.sum().item()),
        "seen_minus_unseen_gap": round(seen_acc - unseen_acc, 4),
    }


def run_overlap_audit(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    checkpoint_dir: str | Path = DEFAULT_CKPT_DIR,
    output_json: str | Path = DEFAULT_OUTPUT_JSON,
    batch_size: int = 128,
    num_workers: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else None)

    dataset_dir = Path(data_root) / IMAGENETTE_DIR_NAME
    _, _, val_ds, _ = load_imagenette_datasets(
        dataset_dir=dataset_dir, split_path=split_path, data_fraction="100pct", aug_mode="finetune", img_size=224
    )
    _, _, _, meta_20 = load_imagenette_datasets(
        dataset_dir=dataset_dir, split_path=split_path, data_fraction="20pct", aug_mode="finetune", img_size=224
    )
    overlap_counts = meta_20["pretrain_overlap_audit"]

    is_unseen = torch.tensor([Path(p).name.startswith("ILSVRC2012_val_") for p, _ in val_ds.samples], dtype=torch.bool)
    # Preload the 3,925 validation tensors into CPU fp16 RAM once (~1.1 GB) to avoid 50x repeated JPEG disk decoding
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    img_chunks: list[torch.Tensor] = []
    tgt_chunks: list[torch.Tensor] = []
    for imgs, tgts in val_loader:
        img_chunks.append(imgs.half())
        tgt_chunks.append(tgts)
    val_imgs_fp16 = torch.cat(img_chunks, dim=0)
    val_tgts = torch.cat(tgt_chunks, dim=0)
    del img_chunks, tgt_chunks

    ckpt_root = Path(checkpoint_dir)
    run_dirs = sorted(d.name for d in ckpt_root.iterdir() if d.is_dir() and (d / "best.pt").is_file()) if ckpt_root.is_dir() else []

    robust_runs = {
        "resnet18_100pct_finetune",
        "vit_small_100pct_finetune",
        "resnet18_100pct_scratch",
        "vit_small_100pct_scratch",
    }

    perturbations: list[tuple[str, Any]] = [
        ("occ_random_30pct", lambda x, idx: apply_occlusion_box_random(x, idx, 0.3, seed)),
        ("occ_random_50pct", lambda x, idx: apply_occlusion_box_random(x, idx, 0.5, seed)),
        ("occ_patch14_50pct", lambda x, idx: apply_occlusion_patch_grid(x, idx, 0.5, seed, grid=14)),
        ("shuffle_4x4", lambda x, idx: apply_patch_shuffle(x, idx, 4, seed)),
        ("shuffle_8x8", lambda x, idx: apply_patch_shuffle(x, idx, 8, seed)),
        ("shuffle_14x14", lambda x, idx: apply_patch_shuffle(x, idx, 14, seed)),
        ("rotate_pos30", lambda x, idx: apply_rotation(x, 30.0)),
        ("rotate_neg30", lambda x, idx: apply_rotation(x, -30.0)),
    ]

    clean_audit: dict[str, Any] = {}
    robustness_audit: dict[str, Any] = {}

    eval_targets: list[tuple[str, Path, bool]] = [(r, ckpt_root / r / "best.pt", r in robust_runs) for r in run_dirs]
    # Also cross-check vit_small_100pct_finetune last.pt (Epoch 30) vs best.pt (Epoch 2)
    vit_last = ckpt_root / "vit_small_100pct_finetune" / "last.pt"
    if vit_last.is_file():
        eval_targets.append(("vit_small_100pct_finetune_last_ep30", vit_last, True))

    print(
        f"[OverlapAudit] Imagenette val={len(val_ds)} | seen(IN1k train)={int((~is_unseen).sum())} "
        f"| unseen(ILSVRC2012_val)={int(is_unseen.sum())}"
    )

    for label_name, ckpt_path, do_robust in eval_targets:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model, spec = build_model(ckpt["model_name"], num_classes=10, pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device).eval()

        clean_m = _eval_stratified_cached(
            model, val_imgs_fp16, val_tgts, is_unseen, device, amp_enabled, amp_dtype, lambda x, idx: x, batch_size=batch_size
        )
        clean_m["checkpoint_epoch"] = int(ckpt.get("epoch", -1))
        clean_m["model"] = ckpt["model_name"]
        clean_m["display_name"] = spec["display_name"]
        clean_audit[label_name] = clean_m
        print(
            f"  {label_name:36s} (ep={clean_m['checkpoint_epoch']:3d}) | "
            f"all={clean_m['all_top1']:6.2f}% | seen={clean_m['seen_in1k_train_top1']:6.2f}% | "
            f"unseen={clean_m['unseen_ilsvrc_val_top1']:6.2f}% ({clean_m['unseen_correct']}/{clean_m['unseen_total']})"
        )

        if do_robust:
            per_p: dict[str, Any] = {"clean": clean_m}
            for pname, pfn in perturbations:
                per_p[pname] = _eval_stratified_cached(
                    model, val_imgs_fp16, val_tgts, is_unseen, device, amp_enabled, amp_dtype, pfn, batch_size=batch_size
                )
            # Symmetric ±30° summary
            rp, rn = per_p["rotate_pos30"], per_p["rotate_neg30"]
            per_p["rotate_pm30"] = {
                "all_top1": round(0.5 * (rp["all_top1"] + rn["all_top1"]), 4),
                "seen_in1k_train_top1": round(0.5 * (rp["seen_in1k_train_top1"] + rn["seen_in1k_train_top1"]), 4),
                "unseen_ilsvrc_val_top1": round(0.5 * (rp["unseen_ilsvrc_val_top1"] + rn["unseen_ilsvrc_val_top1"]), 4),
                "seen_minus_unseen_gap": round(
                    0.5 * (rp["seen_minus_unseen_gap"] + rn["seen_minus_unseen_gap"]), 4
                ),
            }
            robustness_audit[label_name] = per_p
            print(
                f"    -> occ50: seen={per_p['occ_random_50pct']['seen_in1k_train_top1']:5.2f}% "
                f"unseen={per_p['occ_random_50pct']['unseen_ilsvrc_val_top1']:5.2f}% | "
                f"shuf8x8: seen={per_p['shuffle_8x8']['seen_in1k_train_top1']:5.2f}% "
                f"unseen={per_p['shuffle_8x8']['unseen_ilsvrc_val_top1']:5.2f}% | "
                f"shuf14x14: seen={per_p['shuffle_14x14']['seen_in1k_train_top1']:5.2f}% "
                f"unseen={per_p['shuffle_14x14']['unseen_ilsvrc_val_top1']:5.2f}%"
            )

    payload = {
        "system_info": get_system_info(),
        "seed": seed,
        "dataset_overlap_counts": overlap_counts,
        "clean_accuracy_audit": clean_audit,
        "robustness_stratified_audit": robustness_audit,
    }
    save_json(payload, output_json)
    print(f"[OverlapAudit] Saved audit report -> {output_json}")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit Task 1 ImageNet-1k pretraining overlap on Imagenette val")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_JSON))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_overlap_audit(
        data_root=a.data_root,
        split_path=a.split_path,
        checkpoint_dir=a.checkpoint_dir,
        output_json=a.output,
        batch_size=a.batch_size,
        num_workers=a.num_workers,
        seed=a.seed,
    )
