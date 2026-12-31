"""Model factory for Task 1: ResNet-18 (CNN) and ViT-Small (pure IN1k ViT)."""

from __future__ import annotations

from typing import Any

import timm
import torch.nn as nn
from torchvision import models as tv_models
from torchvision.models import ResNet18_Weights

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "resnet18": {
        "display_name": "ResNet-18",
        "family": "cnn",
        "source": "torchvision.models.resnet18",
        "pretrained_tag": "ResNet18_Weights.IMAGENET1K_V1 (ImageNet-1k)",
        "head_prefix": "fc",
    },
    "vit_small": {
        "display_name": "ViT-Small/16",
        "family": "vit",
        "source": "timm:vit_small_patch16_224.augreg_in1k",
        "pretrained_tag": "vit_small_patch16_224.augreg_in1k (ImageNet-1k only)",
        "head_prefix": "head",
    },
}


def build_model(
    model_name: str,
    num_classes: int = 10,
    pretrained: bool = True,
    drop_path_rate: float = 0.0,
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate ResNet-18 or ViT-Small with unified 10-class classification head."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unsupported model: {model_name!r}. Choose from {list(MODEL_SPECS)}")

    spec = dict(MODEL_SPECS[model_name])
    if model_name == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        spec["modification"] = f"Replaced final fc ({in_features} -> {num_classes})"
    elif model_name == "vit_small":
        model = timm.create_model(
            "vit_small_patch16_224.augreg_in1k",
            pretrained=pretrained,
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
        )
        spec["modification"] = (
            f"Replaced classifier head (-> {num_classes}); drop_path_rate={drop_path_rate}"
        )
    else:
        raise AssertionError("Unreachable")

    spec["pretrained"] = pretrained
    spec["num_classes"] = num_classes
    spec["drop_path_rate"] = drop_path_rate if model_name == "vit_small" else 0.0
    spec["params_total"] = int(sum(p.numel() for p in model.parameters()))
    spec["params_trainable"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model, spec


def _is_no_weight_decay(param_name: str, param: nn.Parameter) -> bool:
    if param.ndim <= 1:
        return True
    lower = param_name.lower()
    if lower.endswith(".bias") or "pos_embed" in lower or "cls_token" in lower or "dist_token" in lower:
        return True
    if "bn" in lower or "norm" in lower:
        return True
    return False


def build_optimizer_param_groups(
    model: nn.Module,
    model_name: str,
    lr: float,
    weight_decay: float,
    head_lr_mult: float = 1.0,
) -> list[dict[str, Any]]:
    """Separate decay/no-decay and backbone/head parameter groups cleanly."""
    head_prefix = MODEL_SPECS[model_name]["head_prefix"]
    backbone_decay: list[nn.Parameter] = []
    backbone_no_decay: list[nn.Parameter] = []
    head_decay: list[nn.Parameter] = []
    head_no_decay: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name == head_prefix or name.startswith(f"{head_prefix}.")
        no_wd = _is_no_weight_decay(name, param)
        if is_head:
            (head_no_decay if no_wd else head_decay).append(param)
        else:
            (backbone_no_decay if no_wd else backbone_decay).append(param)

    groups: list[dict[str, Any]] = []
    if backbone_decay:
        groups.append({"params": backbone_decay, "lr": lr, "weight_decay": weight_decay, "group": "backbone_decay"})
    if backbone_no_decay:
        groups.append({"params": backbone_no_decay, "lr": lr, "weight_decay": 0.0, "group": "backbone_no_decay"})
    if head_decay:
        groups.append(
            {"params": head_decay, "lr": lr * head_lr_mult, "weight_decay": weight_decay, "group": "head_decay"}
        )
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": lr * head_lr_mult, "weight_decay": 0.0, "group": "head_no_decay"})
    return groups
