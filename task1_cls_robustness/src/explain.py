"""Explainability extraction for Task 1: ResNet-18 Grad-CAM & ViT-Small Attention Rollout.

Exports:
1. Lightweight structured JSON (confusion matrices, per-class accuracy, spatial attention
   entropy/coverage statistics, and metadata of 8 representative samples) -> results/explain_summary.json
2. Raw numpy arrays (RGB uint8 images + float32 Grad-CAM / Attention Rollout / Last-Layer
   CLS Attention / Per-Head Attention) -> outputs/task1/explain/explain_maps.npz
   ready for downstream visualization & LaTeX report generation.
"""

from __future__ import annotations

import argparse
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from shared.amp_utils import default_num_workers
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
DEFAULT_SUMMARY_JSON = PROJECT_ROOT / "task1_cls_robustness" / "results" / "explain_summary.json"
DEFAULT_MAPS_NPZ = PROJECT_ROOT / "outputs" / "task1" / "explain" / "explain_maps.npz"


class ResNetGradCAM:
    """Standard Grad-CAM extractor targeting ResNet-18 layer4[-1]."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.layer4[-1]
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        self._gradients = grad_out[0].detach()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __call__(self, images: torch.Tensor, target_classes: torch.Tensor | None = None) -> tuple[np.ndarray, torch.Tensor]:
        """Compute normalized (B, H, W) Grad-CAM heatmaps in [0, 1] and logits."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        images = images.detach().clone().requires_grad_(True)
        logits = self.model(images)
        if target_classes is None:
            target_classes = logits.argmax(dim=1)

        selected = logits.gather(1, target_classes.view(-1, 1)).sum()
        selected.backward()

        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))  # (B, 1, h, w)
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)

        cam_np = cam.cpu().numpy().astype(np.float32)
        for i in range(cam_np.shape[0]):
            m = cam_np[i]
            m_min, m_max = float(m.min()), float(m.max())
            cam_np[i] = (m - m_min) / (m_max - m_min + 1e-8)
        return cam_np, logits.detach()


@contextmanager
def _unfused_timm_attention(vit_model: nn.Module) -> Iterator[None]:
    """Temporarily disable PyTorch SDPA fused attention so timm exposes explicit post-softmax attn maps."""
    saved: list[tuple[nn.Module, bool]] = []
    for blk in vit_model.blocks:
        if hasattr(blk.attn, "fused_attn"):
            saved.append((blk.attn, bool(blk.attn.fused_attn)))
            blk.attn.fused_attn = False
    try:
        yield
    finally:
        for attn_mod, old_val in saved:
            attn_mod.fused_attn = old_val


class ViTAttentionExtractor:
    """Extract Attention Rollout (Abnar & Zuidema, 2020) and Last-Layer CLS Attention from timm ViT."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @torch.inference_mode()
    def __call__(
        self, images: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
        """Return (rollout_224, last_cls_224, last_per_head_grid, logits)."""
        self.model.eval()
        layer_attns: list[torch.Tensor] = []
        handles = []

        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            layer_attns.append(out.detach().float())  # (B, H, N, N)

        for blk in self.model.blocks:
            handles.append(blk.attn.attn_drop.register_forward_hook(_hook))

        try:
            with _unfused_timm_attention(self.model):
                logits = self.model(images)
        finally:
            for h in handles:
                h.remove()

        if len(layer_attns) != len(self.model.blocks):
            raise RuntimeError(
                f"Expected {len(self.model.blocks)} ViT attention tensors, captured {len(layer_attns)}."
            )

        bsz, n_heads, n_tokens, _ = layer_attns[0].shape
        n_patches = n_tokens - 1
        grid_size = int(round(math.sqrt(n_patches)))
        if grid_size * grid_size != n_patches:
            raise ValueError(f"Non-square patch count: {n_patches}")

        # Attention Rollout across all transformer blocks
        eye = torch.eye(n_tokens, device=images.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
        joint = eye.clone()
        for attn in layer_attns:
            attn_mean = attn.mean(dim=1)  # (B, N, N)
            attn_res = 0.5 * attn_mean + 0.5 * eye
            attn_res = attn_res / (attn_res.sum(dim=-1, keepdim=True) + 1e-8)
            joint = torch.bmm(attn_res, joint)

        rollout_grid = joint[:, 0, 1:].reshape(bsz, 1, grid_size, grid_size)
        rollout_up = F.interpolate(rollout_grid, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)

        # Last-layer [CLS] attention (mean across heads & per-head grid)
        last_cls_heads = layer_attns[-1][:, :, 0, 1:].reshape(bsz, n_heads, grid_size, grid_size)
        last_cls_mean = last_cls_heads.mean(dim=1, keepdim=True)
        last_cls_up = F.interpolate(last_cls_mean, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)

        rollout_np = _normalize_batch_maps(rollout_up.cpu().numpy().astype(np.float32))
        last_cls_np = _normalize_batch_maps(last_cls_up.cpu().numpy().astype(np.float32))
        per_head_np = last_cls_heads.cpu().numpy().astype(np.float32)
        return rollout_np, last_cls_np, per_head_np, logits


def _normalize_batch_maps(maps: np.ndarray) -> np.ndarray:
    out = np.empty_like(maps, dtype=np.float32)
    for i in range(maps.shape[0]):
        m = maps[i]
        mn, mx = float(m.min()), float(m.max())
        out[i] = (m - mn) / (mx - mn + 1e-8)
    return out


def _spatial_stats(maps: np.ndarray) -> dict[str, float]:
    """Compute quantitative spatial dispersion metrics over a batch of normalized (N, H, W) maps."""
    entropies: list[float] = []
    area_gt_05: list[float] = []
    area_gt_03: list[float] = []
    top10_energy: list[float] = []

    n_pix = maps.shape[1] * maps.shape[2]
    log_n = math.log(n_pix)
    k10 = max(1, int(round(0.10 * n_pix)))

    for m in maps:
        flat = np.clip(m.reshape(-1).astype(np.float64), 0.0, None)
        s = flat.sum()
        if s <= 1e-12:
            p = np.full_like(flat, 1.0 / n_pix)
        else:
            p = flat / s
        ent = -np.sum(p * np.log(p + 1e-12)) / log_n
        entropies.append(float(ent))
        area_gt_05.append(float((m > 0.5).mean()))
        area_gt_03.append(float((m > 0.3).mean()))
        top10 = float(np.partition(p, -k10)[-k10:].sum())
        top10_energy.append(top10)

    return {
        "num_samples": int(len(maps)),
        "norm_spatial_entropy_mean": round(float(np.mean(entropies)), 4),
        "norm_spatial_entropy_std": round(float(np.std(entropies)), 4),
        "high_salience_area_gt05_mean": round(float(np.mean(area_gt_05)), 4),
        "high_salience_area_gt03_mean": round(float(np.mean(area_gt_03)), 4),
        "top10pct_energy_mean": round(float(np.mean(top10_energy)), 4),
    }


def _denorm_to_uint8(tensor_chw: torch.Tensor) -> np.ndarray:
    t = tensor_chw.detach()
    mean = torch.tensor(IMAGENET_MEAN, device=t.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=t.device).view(3, 1, 1)
    img = (t * std + mean).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


@torch.inference_mode()
def _collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(probs.argmax(dim=1).cpu().numpy())
        all_targets.append(targets.numpy())
    return np.concatenate(all_probs, axis=0), np.concatenate(all_preds, axis=0), np.concatenate(all_targets, axis=0)


def _confusion_matrix(targets: np.ndarray, preds: np.ndarray, num_classes: int = 10) -> list[list[int]]:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for y, p in zip(targets, preds):
        cm[int(y), int(p)] += 1
    return cm.tolist()


def _select_representative_samples(
    targets: np.ndarray,
    cnn_preds: np.ndarray,
    cnn_probs: np.ndarray,
    vit_preds: np.ndarray,
    vit_probs: np.ndarray,
    preferred_classes: tuple[int, ...] = (4, 9, 1),  # church, parachute, English springer
) -> list[tuple[int, str]]:
    """Select 8 diagnostic samples: 3 both_correct, 2 cnn_only, 2 vit_only, 1 both_wrong."""
    selected: list[tuple[int, str]] = []
    used: set[int] = set()

    both_ok = np.where((cnn_preds == targets) & (vit_preds == targets))[0]
    cnn_only = np.where((cnn_preds == targets) & (vit_preds != targets))[0]
    vit_only = np.where((cnn_preds != targets) & (vit_preds == targets))[0]
    both_err = np.where((cnn_preds != targets) & (vit_preds != targets))[0]

    # 3 both_correct from distinct preferred classes with high joint confidence
    for cls_id in preferred_classes:
        cand = [int(i) for i in both_ok if int(targets[i]) == cls_id and int(i) not in used]
        if cand:
            best_i = max(cand, key=lambda i: float(cnn_probs[i, cls_id] + vit_probs[i, cls_id]))
            selected.append((best_i, "both_correct"))
            used.add(best_i)
    while len([x for x in selected if x[1] == "both_correct"]) < 3 and len(both_ok) > len(used):
        rem = [int(i) for i in both_ok if int(i) not in used]
        if not rem:
            break
        best_i = max(rem, key=lambda i: float(cnn_probs[i, targets[i]] + vit_probs[i, targets[i]]))
        selected.append((best_i, "both_correct"))
        used.add(best_i)

    # 2 cnn_only (highest confidence margin in CNN's favor)
    cnn_ranked = sorted(
        [int(i) for i in cnn_only if int(i) not in used],
        key=lambda i: float(cnn_probs[i, targets[i]] - vit_probs[i, targets[i]]),
        reverse=True,
    )
    for i in cnn_ranked[:2]:
        selected.append((i, "cnn_only"))
        used.add(i)

    # 2 vit_only (highest confidence margin in ViT's favor)
    vit_ranked = sorted(
        [int(i) for i in vit_only if int(i) not in used],
        key=lambda i: float(vit_probs[i, targets[i]] - cnn_probs[i, targets[i]]),
        reverse=True,
    )
    for i in vit_ranked[:2]:
        selected.append((i, "vit_only"))
        used.add(i)

    # 1 both_wrong (confident failure)
    err_ranked = sorted(
        [int(i) for i in both_err if int(i) not in used],
        key=lambda i: float(cnn_probs[i, cnn_preds[i]] + vit_probs[i, vit_preds[i]]),
        reverse=True,
    )
    if err_ranked:
        selected.append((err_ranked[0], "both_wrong"))
        used.add(err_ranked[0])

    return selected


def run_explain(
    cnn_run: str = "resnet18_100pct_finetune",
    vit_run: str = "vit_small_100pct_finetune",
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    checkpoint_dir: str | Path = DEFAULT_CKPT_DIR,
    summary_json: str | Path = DEFAULT_SUMMARY_JSON,
    maps_npz: str | Path = DEFAULT_MAPS_NPZ,
    stat_samples_per_class: int = 50,
    batch_size: int = 64,
    num_workers: int = 4,
    seed: int = 42,
    sample_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Run prediction comparison, quantitative attention stats, and 8-sample map extraction."""
    set_seed(seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_root = Path(checkpoint_dir)

    cnn_ckpt = torch.load(ckpt_root / cnn_run / "best.pt", map_location=device, weights_only=True)
    vit_ckpt = torch.load(ckpt_root / vit_run / "best.pt", map_location=device, weights_only=True)

    cnn_model, _ = build_model(cnn_ckpt["model_name"], num_classes=10, pretrained=False)
    cnn_model.load_state_dict(cnn_ckpt["state_dict"])
    cnn_model = cnn_model.to(device).eval()

    vit_model, _ = build_model(vit_ckpt["model_name"], num_classes=10, pretrained=False)
    vit_model.load_state_dict(vit_ckpt["state_dict"])
    vit_model = vit_model.to(device).eval()

    dataset_dir = Path(data_root) / IMAGENETTE_DIR_NAME
    _, _, val_ds, data_meta = load_imagenette_datasets(
        dataset_dir=dataset_dir, split_path=split_path, data_fraction="100pct", aug_mode="finetune", img_size=224
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print(f"[Explain] Running full validation predictions ({len(val_ds)} images) ...")
    cnn_probs, cnn_preds, targets = _collect_predictions(cnn_model, val_loader, device)
    vit_probs, vit_preds, _ = _collect_predictions(vit_model, val_loader, device)

    agreement = {
        "total": int(len(targets)),
        "both_correct": int(((cnn_preds == targets) & (vit_preds == targets)).sum()),
        "cnn_only_correct": int(((cnn_preds == targets) & (vit_preds != targets)).sum()),
        "vit_only_correct": int(((cnn_preds != targets) & (vit_preds == targets)).sum()),
        "both_wrong": int(((cnn_preds != targets) & (vit_preds != targets)).sum()),
        "cnn_top1": round(100.0 * float((cnn_preds == targets).mean()), 4),
        "vit_top1": round(100.0 * float((vit_preds == targets).mean()), 4),
    }
    print(f"  Agreement: {agreement}")

    # Quantitative attention dispersion statistics on stratified validation subset
    rng = np.random.default_rng(seed)
    stat_indices: list[int] = []
    for cls_id in range(data_meta["num_classes"]):
        cls_idx = np.where(targets == cls_id)[0]
        k = min(stat_samples_per_class, len(cls_idx))
        chosen = sorted(int(i) for i in rng.choice(cls_idx, size=k, replace=False))
        stat_indices.extend(chosen)

    gradcam = ResNetGradCAM(cnn_model)
    vit_attn = ViTAttentionExtractor(vit_model)

    print(f"[Explain] Computing quantitative Grad-CAM & Attention Rollout stats on {len(stat_indices)} samples ...")
    cnn_stat_maps: list[np.ndarray] = []
    vit_rollout_stat_maps: list[np.ndarray] = []
    vit_last_stat_maps: list[np.ndarray] = []

    stat_bs = 32
    for start in range(0, len(stat_indices), stat_bs):
        batch_idx = stat_indices[start : start + stat_bs]
        imgs = torch.stack([val_ds[i][0] for i in batch_idx], dim=0).to(device)
        cam_pred, _ = gradcam(imgs, target_classes=None)
        roll_maps, last_maps, _, _ = vit_attn(imgs)
        cnn_stat_maps.append(cam_pred)
        vit_rollout_stat_maps.append(roll_maps)
        vit_last_stat_maps.append(last_maps)

    spatial_statistics = {
        "cnn_gradcam": _spatial_stats(np.concatenate(cnn_stat_maps, axis=0)),
        "vit_attention_rollout": _spatial_stats(np.concatenate(vit_rollout_stat_maps, axis=0)),
        "vit_last_layer_cls": _spatial_stats(np.concatenate(vit_last_stat_maps, axis=0)),
    }
    print(f"  Spatial entropy | CNN={spatial_statistics['cnn_gradcam']['norm_spatial_entropy_mean']:.4f} | "
          f"ViT Rollout={spatial_statistics['vit_attention_rollout']['norm_spatial_entropy_mean']:.4f} | "
          f"ViT Last={spatial_statistics['vit_last_layer_cls']['norm_spatial_entropy_mean']:.4f}")

    # Representative 8 samples for visual comparison
    if sample_indices:
        selected_pairs = [(int(i), "custom") for i in sample_indices]
    else:
        selected_pairs = _select_representative_samples(targets, cnn_preds, cnn_probs, vit_preds, vit_probs)

    sel_idx = [i for i, _ in selected_pairs]
    sel_imgs = torch.stack([val_ds[i][0] for i in sel_idx], dim=0).to(device)
    sel_true = torch.tensor([int(targets[i]) for i in sel_idx], dtype=torch.long, device=device)

    cam_pred_sel, _ = gradcam(sel_imgs, target_classes=None)
    cam_true_sel, _ = gradcam(sel_imgs, target_classes=sel_true)
    vit_roll_sel, vit_last_sel, vit_heads_sel, _ = vit_attn(sel_imgs)
    gradcam.close()

    rgb_uint8 = np.stack([_denorm_to_uint8(x) for x in sel_imgs], axis=0)
    class_names = data_meta["class_names"]

    selected_meta: list[dict[str, Any]] = []
    for k, (idx, category) in enumerate(selected_pairs):
        y_true = int(targets[idx])
        c_pred = int(cnn_preds[idx])
        v_pred = int(vit_preds[idx])
        c_top3 = np.argsort(-cnn_probs[idx])[:3]
        v_top3 = np.argsort(-vit_probs[idx])[:3]
        selected_meta.append(
            {
                "slot": k,
                "val_index": idx,
                "category": category,
                "rel_path": val_ds.samples[idx][0],
                "true_label": y_true,
                "true_name": class_names[y_true],
                "cnn_pred": c_pred,
                "cnn_pred_name": class_names[c_pred],
                "cnn_conf": round(float(cnn_probs[idx, c_pred]), 4),
                "cnn_top3": [{"label": int(j), "name": class_names[int(j)], "prob": round(float(cnn_probs[idx, j]), 4)} for j in c_top3],
                "vit_pred": v_pred,
                "vit_pred_name": class_names[v_pred],
                "vit_conf": round(float(vit_probs[idx, v_pred]), 4),
                "vit_top3": [{"label": int(j), "name": class_names[int(j)], "prob": round(float(vit_probs[idx, j]), 4)} for j in v_top3],
            }
        )

    ensure_dir(Path(maps_npz).parent)
    np.savez_compressed(
        maps_npz,
        val_indices=np.array(sel_idx, dtype=np.int64),
        rgb_uint8=rgb_uint8,
        cnn_gradcam_pred=cam_pred_sel,
        cnn_gradcam_true=cam_true_sel,
        vit_rollout=vit_roll_sel,
        vit_last_cls=vit_last_sel,
        vit_last_per_head=vit_heads_sel,
    )

    per_class_acc = []
    for c_idx, c_name in enumerate(class_names):
        mask = targets == c_idx
        per_class_acc.append(
            {
                "label": c_idx,
                "name": c_name,
                "count": int(mask.sum()),
                "cnn_acc": round(100.0 * float((cnn_preds[mask] == targets[mask]).mean()), 2),
                "vit_acc": round(100.0 * float((vit_preds[mask] == targets[mask]).mean()), 2),
            }
        )

    summary = {
        "system_info": get_system_info(),
        "cnn_run": cnn_run,
        "vit_run": vit_run,
        "seed": seed,
        "maps_npz": rel_path_str(maps_npz, PROJECT_ROOT),
        "class_names": class_names,
        "agreement": agreement,
        "per_class_accuracy": per_class_acc,
        "cnn_confusion_matrix": _confusion_matrix(targets, cnn_preds, len(class_names)),
        "vit_confusion_matrix": _confusion_matrix(targets, vit_preds, len(class_names)),
        "spatial_statistics": spatial_statistics,
        "selected_samples": selected_meta,
    }
    save_json(summary, summary_json)
    print(f"[Explain] Saved summary -> {summary_json} and raw maps -> {maps_npz}")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract Grad-CAM and ViT Attention Rollout maps & stats (Task 1)")
    p.add_argument("--cnn-run", type=str, default="resnet18_100pct_finetune")
    p.add_argument("--vit-run", type=str, default="vit_small_100pct_finetune")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--summary-json", type=str, default=str(DEFAULT_SUMMARY_JSON))
    p.add_argument("--maps-npz", type=str, default=str(DEFAULT_MAPS_NPZ))
    p.add_argument("--stat-samples-per-class", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=default_num_workers(4))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-indices", nargs="+", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_explain(
        cnn_run=args.cnn_run,
        vit_run=args.vit_run,
        data_root=args.data_root,
        split_path=args.split_path,
        checkpoint_dir=args.checkpoint_dir,
        summary_json=args.summary_json,
        maps_npz=args.maps_npz,
        stat_samples_per_class=args.stat_samples_per_class,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        sample_indices=args.sample_indices,
    )
