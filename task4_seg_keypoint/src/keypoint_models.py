"""Human 17-keypoint models, Bone Loss, heatmap decoding, and PCK/OKS metrics for Task 4."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from task4_seg_keypoint.src.data import COCO_KEYPOINT_NAMES, COCO_OKS_SIGMAS, COCO_SKELETON_BONES

PART_GROUPS: dict[str, list[int]] = {
    "head": [0, 1, 2, 3, 4],
    "torso": [5, 6, 11, 12],
    "elbows_knees": [7, 8, 13, 14],
    "wrists_ankles": [9, 10, 15, 16],
    "wrists": [9, 10],
    "ankles": [15, 16],
}


class ResNet18HeatmapPose(nn.Module):
    """SimpleBaseline-style ResNet-18 + 3 transposed conv layers -> (B, 17, 64, 48) heatmaps."""

    def __init__(self, num_keypoints: int = 17, pretrained: bool = True) -> None:
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
        )  # Input (256, 192) -> (512, 8, 6)
        self.deconv = nn.Sequential(
            # (8,6) -> (16,12)
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # (16,12) -> (32,24)
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # (32,24) -> (64,48)
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.final_layer = nn.Conv2d(256, num_keypoints, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_layer(self.deconv(self.backbone(x)))


class ResNet18DirectPose(nn.Module):
    """Direct coordinate regression baseline: ResNet-18 + MLP -> (B, 17, 2) in [0, 1]."""

    def __init__(self, num_keypoints: int = 17, pretrained: bool = True) -> None:
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
            base.avgpool,
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, num_keypoints * 2),
            nn.Sigmoid(),
        )
        self.num_keypoints = num_keypoints

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).view(-1, self.num_keypoints, 2)


def soft_argmax_2d(heatmaps: torch.Tensor, beta: float = 20.0) -> torch.Tensor:
    """Differentiable spatial Soft-Argmax returning normalized (B, K, 2) coordinates in [0, 1]."""
    b, k, h, w = heatmaps.shape
    probs = F.softmax(heatmaps.float().view(b, k, -1) * beta, dim=-1).view(b, k, h, w)
    xs = torch.linspace(0.0, 1.0, w, device=heatmaps.device, dtype=torch.float32).view(1, 1, 1, w)
    ys = torch.linspace(0.0, 1.0, h, device=heatmaps.device, dtype=torch.float32).view(1, 1, h, 1)
    pred_x = (probs * xs).sum(dim=(2, 3))
    pred_y = (probs * ys).sum(dim=(2, 3))
    return torch.stack([pred_x, pred_y], dim=-1)


def decode_heatmaps_argmax_offset(
    heatmaps: torch.Tensor, in_h: int = 256, in_w: int = 192
) -> np.ndarray:
    """Standard SimpleBaseline decoding: peak argmax + 0.25-pixel sub-pixel neighbor offset -> (B, K, 2) px."""
    hm = heatmaps.detach().float().cpu().numpy()
    b, k, h, w = hm.shape
    flat = hm.reshape(b, k, -1)
    idx = np.argmax(flat, axis=-1)
    py = (idx // w).astype(np.float32)
    px = (idx % w).astype(np.float32)

    # Quarter-pixel shift toward second-highest adjacent pixel along x and y
    for bi in range(b):
        for ki in range(k):
            x0, y0 = int(px[bi, ki]), int(py[bi, ki])
            if 1 <= x0 < w - 1:
                dx = hm[bi, ki, y0, x0 + 1] - hm[bi, ki, y0, x0 - 1]
                px[bi, ki] += 0.25 * float(np.sign(dx))
            if 1 <= y0 < h - 1:
                dy = hm[bi, ki, y0 + 1, x0] - hm[bi, ki, y0 - 1, x0]
                py[bi, ki] += 0.25 * float(np.sign(dy))

    stride_x = in_w / float(w)
    stride_y = in_h / float(h)
    coords = np.stack([px * stride_x, py * stride_y], axis=-1)
    return coords.astype(np.float32)


def compute_bone_loss(
    pred_coords_norm: torch.Tensor, gt_coords_norm: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Anatomical Bone Loss: L1 loss on bone vectors + Euclidean bone lengths across 16 COCO limbs."""
    total = pred_coords_norm.new_tensor(0.0)
    valid_bones = pred_coords_norm.new_tensor(0.0)
    for i, j in COCO_SKELETON_BONES:
        w_pair = weights[:, i] * weights[:, j]  # (B,) 1 only if both endpoints visible
        if w_pair.sum() <= 0:
            continue
        pred_vec = pred_coords_norm[:, j] - pred_coords_norm[:, i]
        gt_vec = gt_coords_norm[:, j] - gt_coords_norm[:, i]
        vec_err = F.smooth_l1_loss(pred_vec, gt_vec, reduction="none", beta=0.05).mean(dim=-1)
        pred_len = torch.sqrt((pred_vec**2).sum(dim=-1) + 1e-6)
        gt_len = torch.sqrt((gt_vec**2).sum(dim=-1) + 1e-6)
        len_err = torch.abs(pred_len - gt_len)
        total = total + ((vec_err + len_err) * w_pair).sum()
        valid_bones = valid_bones + w_pair.sum()
    return total / (valid_bones + 1e-6)


def map_crop_coords_to_orig(coords_crop_px: np.ndarray, inv_mats: np.ndarray) -> np.ndarray:
    """Transform (N, K, 2) crop pixel predictions back to original image coordinates via (N, 2, 3) inv_mats."""
    ones = np.ones((*coords_crop_px.shape[:2], 1), dtype=np.float32)
    hom = np.concatenate([coords_crop_px.astype(np.float32), ones], axis=-1)  # (N, K, 3)
    return np.einsum("nkc,ndc->nkd", hom, inv_mats.astype(np.float32)).astype(np.float32)


def compute_keypoint_metrics(
    pred_px: np.ndarray,
    gt_px: np.ndarray,
    weights: np.ndarray,
    in_h: int = 256,
    in_w: int = 192,
    inv_mats: np.ndarray | None = None,
    orig_gt_px: np.ndarray | None = None,
    orig_bboxes: np.ndarray | None = None,
    orig_areas: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute PCK@0.05, PCK@0.10, COCO OKS mean/AP, and per-part accuracy.

    When `inv_mats`, `orig_gt_px`, `orig_bboxes`, and `orig_areas` are provided, predictions are
    mapped back into original image coordinates so:
      - PCK@0.05 / PCK@0.10 are normalized per-person by tight bbox diagonal `hypot(bw, bh)`
        (plus `PCK_maxside@0.05/0.10` normalized by `max(bw, bh)`).
      - COCO OKS uses each person's exact ground-truth segmentation area `s^2 = orig_area`.
    """
    use_orig = (
        inv_mats is not None
        and orig_gt_px is not None
        and orig_bboxes is not None
        and orig_areas is not None
    )
    if use_orig:
        pred_eval = map_crop_coords_to_orig(pred_px, inv_mats)
        gt_eval = orig_gt_px.astype(np.float32)
        dists = np.linalg.norm(pred_eval - gt_eval, axis=-1)  # (N, 17)
        bw = np.maximum(orig_bboxes[:, 2].astype(np.float32), 1.0)
        bh = np.maximum(orig_bboxes[:, 3].astype(np.float32), 1.0)
        ref_diag = np.hypot(bw, bh)[:, None]  # (N, 1)
        ref_maxside = np.maximum(bw, bh)[:, None]  # (N, 1)
        norm_dists = dists / ref_diag
        norm_dists_maxside = dists / ref_maxside
        s2_arr = np.maximum(orig_areas.astype(np.float32), 1.0)
        pck_norm_note = "original_image_tight_bbox_diagonal"
        oks_scale_note = "exact_coco_gt_segmentation_area"
    else:
        dists = np.linalg.norm(pred_px - gt_px, axis=-1)  # (N, 17)
        ref_scale = math.hypot(in_h, in_w)
        norm_dists = dists / ref_scale
        norm_dists_maxside = dists / float(max(in_h, in_w))
        s2_arr = np.full((len(pred_px),), float(in_h * in_w) / (1.25 * 1.25), dtype=np.float32)
        pck_norm_note = "crop_diagonal_fallback"
        oks_scale_note = "crop_area_fallback"

    vis_mask = weights > 0.5

    def _pck(dist_mat: np.ndarray, thresh: float, joint_indices: list[int] | None = None) -> float:
        if joint_indices is None:
            m = vis_mask
            d = dist_mat
        else:
            m = vis_mask[:, joint_indices]
            d = dist_mat[:, joint_indices]
        denom = int(m.sum())
        if denom == 0:
            return 0.0
        return round(100.0 * float((d[m] <= thresh).mean()), 3)

    k2 = (2.0 * COCO_OKS_SIGMAS) ** 2  # (17,)
    oks_per_inst: list[float] = []
    for n in range(len(pred_px)):
        m = vis_mask[n]
        if not np.any(m):
            continue
        e = (dists[n, m] ** 2) / (2.0 * float(s2_arr[n]) * k2[m])
        oks_per_inst.append(float(np.mean(np.exp(-e))))

    oks_arr = np.asarray(oks_per_inst, dtype=np.float32) if oks_per_inst else np.zeros((1,), dtype=np.float32)
    oks_thresholds = np.arange(0.50, 0.96, 0.05)
    oks_ap = float(np.mean([(oks_arr >= t).mean() for t in oks_thresholds]))

    per_part: dict[str, dict[str, float]] = {}
    for gname, j_ids in PART_GROUPS.items():
        per_part[gname] = {
            "PCK@0.05": _pck(norm_dists, 0.05, j_ids),
            "PCK@0.10": _pck(norm_dists, 0.10, j_ids),
        }

    per_joint: list[dict[str, Any]] = []
    for j, jname in enumerate(COCO_KEYPOINT_NAMES):
        per_joint.append(
            {
                "id": j,
                "name": jname,
                "PCK@0.05": _pck(norm_dists, 0.05, [j]),
                "PCK@0.10": _pck(norm_dists, 0.10, [j]),
            }
        )

    return {
        "num_instances": int(len(pred_px)),
        "pck_normalization": pck_norm_note,
        "oks_scale_source": oks_scale_note,
        "PCK@0.05": _pck(norm_dists, 0.05),
        "PCK@0.10": _pck(norm_dists, 0.10),
        "PCK_maxside@0.05": _pck(norm_dists_maxside, 0.05),
        "PCK_maxside@0.10": _pck(norm_dists_maxside, 0.10),
        "OKS_mean": round(100.0 * float(oks_arr.mean()), 3),
        "OKS_AP_50": round(100.0 * float((oks_arr >= 0.50).mean()), 3),
        "OKS_AP_75": round(100.0 * float((oks_arr >= 0.75).mean()), 3),
        "OKS_AP_50_95": round(100.0 * oks_ap, 3),
        "per_part": per_part,
        "per_joint": per_joint,
    }
