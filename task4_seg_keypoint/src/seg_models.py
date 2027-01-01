"""Semantic segmentation models & DenseCRF post-processing for Task 4.

Includes:
- Lightweight U-Net (ResNet-18 encoder + skip-connected decoder, also used for quantization)
- DeepLabV3-ResNet50 with configurable ASPP atrous rates: (6, 12, 18), (2, 4, 6), or (1, 1, 1)
- SegFormer-B0 (Transformer segmentation via HuggingFace transformers)
- Bilateral Mean-Field DenseCRF post-processor (uses pydensecrf if installed, else pure PyTorch GPU bilateral mean-field)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
from torchvision.models.segmentation.deeplabv3 import ASPP, DeepLabHead
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetResNet18(nn.Module):
    """Lightweight ResNet-18 U-Net for binary person segmentation & INT8/FP16 quantization."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        enc = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # 64, H/2
        self.maxpool = enc.maxpool  # H/4
        self.enc1 = enc.layer1  # 64, H/4
        self.enc2 = enc.layer2  # 128, H/8
        self.enc3 = enc.layer3  # 256, H/16
        self.enc4 = enc.layer4  # 512, H/32

        self.dec3 = _ConvBlock(512 + 256, 256)
        self.dec2 = _ConvBlock(256 + 128, 128)
        self.dec1 = _ConvBlock(128 + 64, 64)
        self.dec0 = _ConvBlock(64 + 64, 32)
        self.out_conv = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.enc1(self.maxpool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        d3 = self.dec3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        d0 = self.dec0(torch.cat([F.interpolate(d1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        logits = self.out_conv(F.interpolate(d0, size=(h, w), mode="bilinear", align_corners=False))
        return logits


class DeepLabV3Wrapper(nn.Module):
    """DeepLabV3-ResNet50 with configurable ASPP atrous dilation rates."""

    def __init__(
        self,
        num_classes: int = 2,
        atrous_rates: tuple[int, int, int] = (6, 12, 18),
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained else None
        base = deeplabv3_resnet50(weights=weights, weights_backbone=None if not pretrained else None)
        # Replace classifier head with requested atrous_rates and num_classes
        new_head = DeepLabHead(2048, num_classes)
        if atrous_rates != (12, 24, 36):
            new_head[0] = ASPP(2048, list(atrous_rates), out_channels=256)
        base.classifier = new_head
        base.aux_classifier = None
        self.model = base
        self.atrous_rates = atrous_rates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["out"]


class SegFormerWrapper(nn.Module):
    """Transformer segmentation model (SegFormer-B0) outputting full-resolution logits."""

    def __init__(
        self,
        num_classes: int = 2,
        model_id: str = "nvidia/segformer-b0-finetuned-ade-512-512",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_id, num_labels=num_classes, ignore_mismatched_sizes=True
            )
        else:
            self.model = SegformerForSemanticSegmentation(SegformerConfig(num_labels=num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_seg_model(
    arch: str,
    num_classes: int = 2,
    atrous_rates: tuple[int, int, int] = (6, 12, 18),
    pretrained: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    if arch == "unet_resnet18":
        m: nn.Module = UNetResNet18(num_classes=num_classes, pretrained=pretrained)
        meta = {"arch": arch, "display_name": "U-Net (ResNet-18)", "family": "cnn"}
    elif arch == "deeplabv3_r50":
        m = DeepLabV3Wrapper(num_classes=num_classes, atrous_rates=atrous_rates, pretrained=pretrained)
        meta = {
            "arch": arch,
            "display_name": f"DeepLabV3-R50 (rates={atrous_rates})",
            "family": "cnn",
            "atrous_rates": list(atrous_rates),
        }
    elif arch == "segformer_b0":
        m = SegFormerWrapper(num_classes=num_classes, pretrained=pretrained)
        meta = {"arch": arch, "display_name": "SegFormer-B0", "family": "transformer"}
    else:
        raise ValueError(f"Unknown segmentation arch: {arch!r}")
    meta["params_total"] = int(sum(p.numel() for p in m.parameters()))
    return m, meta


def apply_densecrf_postprocess(
    image_rgb_uint8: np.ndarray,
    probs_chw: np.ndarray,
    n_iters: int = 5,
    sxy_bilat: float = 15.0,
    srgb_bilat: float = 15.0,
    compat_bilat: float = 5.0,
    sxy_gauss: float = 3.0,
    compat_gauss: float = 2.0,
) -> tuple[np.ndarray, str]:
    """Refine binary segmentation probabilities with DenseCRF.

    Uses pydensecrf if installed; otherwise runs a pure PyTorch/NumPy local bilateral mean-field
    CRF approximation (Gaussian spatial + RGB appearance pairwise potentials, Potts compatibility).
    """
    try:
        import pydensecrf.densecrf as dcrf  # type: ignore
        from pydensecrf.utils import unary_from_softmax  # type: ignore

        c, h, w = probs_chw.shape
        d = dcrf.DenseCRF2D(w, h, c)
        unary = unary_from_softmax(np.clip(probs_chw, 1e-6, 1.0 - 1e-6).astype(np.float32))
        d.setUnaryEnergy(np.ascontiguousarray(unary))
        d.addPairwiseGaussian(sxy=sxy_gauss, compat=compat_gauss)
        d.addPairwiseBilateral(sxy=sxy_bilat, srgb=srgb_bilat, rgbim=np.ascontiguousarray(image_rgb_uint8), compat=compat_bilat)
        q = np.array(d.inference(n_iters), dtype=np.float32).reshape(c, h, w)
        return q.argmax(axis=0).astype(np.uint8), "pydensecrf"
    except ImportError:
        pass

    # Pure PyTorch local-window bilateral + spatial Gaussian mean-field CRF (GPU-accelerated if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_t = torch.from_numpy(image_rgb_uint8.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)  # (1,3,H,W)
    probs = torch.from_numpy(np.clip(probs_chw, 1e-6, 1.0 - 1e-6).astype(np.float32)).unsqueeze(0).to(device)
    unary = -torch.log(probs)
    q = probs.clone()

    radius = 5
    k = 2 * radius + 1
    yy, xx = torch.meshgrid(
        torch.arange(-radius, radius + 1, device=device, dtype=torch.float32),
        torch.arange(-radius, radius + 1, device=device, dtype=torch.float32),
        indexing="ij",
    )
    dist2 = (xx**2 + yy**2).reshape(1, k * k, 1, 1)
    k_spatial_g = torch.exp(-dist2 / (2.0 * sxy_gauss**2))
    k_spatial_b = torch.exp(-dist2 / (2.0 * sxy_bilat**2))
    center_idx = (k * k) // 2
    k_spatial_g[:, center_idx] = 0.0
    k_spatial_b[:, center_idx] = 0.0

    # Precompute bilateral appearance weights once per image
    img_pad = F.pad(img_t, (radius, radius, radius, radius), mode="reflect")
    img_patches = F.unfold(img_pad, kernel_size=k).view(1, 3, k * k, img_t.shape[2], img_t.shape[3])
    color_diff2 = ((img_patches - img_t.unsqueeze(2)) ** 2).sum(dim=1)  # (1, k*k, H, W)
    w_bilat = k_spatial_b * torch.exp(-color_diff2 / (2.0 * srgb_bilat**2))
    w_bilat = w_bilat / (w_bilat.sum(dim=1, keepdim=True) + 1e-8)
    w_gauss = k_spatial_g / (k_spatial_g.sum(dim=1, keepdim=True) + 1e-8)

    c_num = probs.shape[1]
    h_img, w_img = img_t.shape[2], img_t.shape[3]
    for _ in range(n_iters):
        q_pad = F.pad(q, (radius, radius, radius, radius), mode="reflect")
        q_patches = F.unfold(q_pad, kernel_size=k).view(1, c_num, k * k, h_img, w_img)
        msg_b = (q_patches * w_bilat.unsqueeze(1)).sum(dim=2)
        msg_g = (q_patches * w_gauss.unsqueeze(1)).sum(dim=2)
        # Potts compatibility: penalize disagreeing neighbors (equiv. reward agreeing neighbors)
        energy = unary - (compat_bilat * msg_b + compat_gauss * msg_g)
        q = F.softmax(-energy, dim=1)

    return q.squeeze(0).argmax(dim=0).cpu().numpy().astype(np.uint8), "pytorch_bilateral_meanfield_crf"
