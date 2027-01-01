"""STL-10 dataset loading, deterministic unlabeled/labeled splits, and augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from shared.io_utils import ensure_dir, load_json, save_json
from shared.seed import make_generator, seed_worker

STL10_CLASSES = [
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck",
]

STL10_MEAN = (0.4467, 0.4398, 0.4066)
STL10_STD = (0.2603, 0.2566, 0.2713)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TwoViewTransform:
    """Apply the same stochastic augmentation twice to produce a positive pair (x1, x2)."""

    def __init__(self, base_transform: Any) -> None:
        self.base_transform = base_transform

    def __call__(self, img: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base_transform(img), self.base_transform(img)


def build_simclr_transform(aug_mode: str = "full", img_size: int = 96) -> TwoViewTransform:
    """Build two-view SimCLR/SimSiam augmentation (full vs weak ablation)."""
    if aug_mode == "full":
        color_jitter = transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        base = transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.2, 1.0), interpolation=InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply([color_jitter], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=STL10_MEAN, std=STL10_STD),
            ]
        )
    elif aug_mode == "weak":
        # Ablation: drop ColorJitter, Grayscale, and GaussianBlur to measure reliance on color distortion
        base = transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.2, 1.0), interpolation=InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=STL10_MEAN, std=STL10_STD),
            ]
        )
    else:
        raise ValueError(f"Unsupported SimCLR aug_mode: {aug_mode!r}")
    return TwoViewTransform(base)


def build_recon_transform(train: bool = True, img_size: int = 96) -> transforms.Compose:
    """Reconstruction transform mapping images into [0, 1] for pixel reconstruction MSE/BCE."""
    ops: list[Any] = []
    if train:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    if img_size != 96:
        ops.append(transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC))
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


def build_eval_transform(img_size: int = 96, normalize: str = "stl10") -> transforms.Compose:
    """Deterministic evaluation transform for STL-10 or ImageNet-pretrained encoders."""
    ops: list[Any] = []
    if img_size != 96:
        ops.append(transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC))
    ops.append(transforms.ToTensor())
    if normalize == "stl10":
        ops.append(transforms.Normalize(mean=STL10_MEAN, std=STL10_STD))
    elif normalize == "imagenet":
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    elif normalize == "none":
        pass
    else:
        raise ValueError(f"Unknown normalize mode: {normalize!r}")
    return transforms.Compose(ops)


def build_supervised_train_transform(img_size: int = 96) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=STL10_MEAN, std=STL10_STD),
        ]
    )


def prepare_stl10_splits(
    data_root: str | Path,
    splits_dir: str | Path,
    unlabeled_size: int = 30000,
    seed: int = 42,
    overwrite: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Download STL-10 and persist deterministic unlabeled subset and 10/50/500 per-class splits."""
    data_root = ensure_dir(Path(data_root).resolve())
    splits_dir = ensure_dir(Path(splits_dir).resolve())

    unlabeled_ds = datasets.STL10(root=str(data_root), split="unlabeled", download=True)
    train_ds = datasets.STL10(root=str(data_root), split="train", download=True)
    test_ds = datasets.STL10(root=str(data_root), split="test", download=True)

    unlabeled_path = splits_dir / f"stl10_unlabeled_{unlabeled_size // 1000}k_seed{seed}.json"
    labeled_path = splits_dir / f"stl10_labeled_splits_seed{seed}.json"

    if unlabeled_path.is_file() and not overwrite:
        unlabeled_meta = load_json(unlabeled_path)
    else:
        rng = np.random.default_rng(seed)
        total_u = len(unlabeled_ds)
        n_pick = min(unlabeled_size, total_u)
        indices = sorted(int(i) for i in rng.choice(total_u, size=n_pick, replace=False))
        unlabeled_meta = {
            "dataset": "STL-10",
            "split": "unlabeled",
            "seed": seed,
            "total_unlabeled": total_u,
            "selected_unlabeled": n_pick,
            "indices": indices,
        }
        save_json(unlabeled_meta, unlabeled_path)

    if labeled_path.is_file() and not overwrite:
        labeled_meta = load_json(labeled_path)
    else:
        labels = np.asarray(train_ds.labels, dtype=np.int64)
        rng = np.random.default_rng(seed)
        shots_map: dict[str, list[int]] = {}
        per_class_order: dict[int, list[int]] = {}
        for cls_id in range(10):
            cls_idx = np.where(labels == cls_id)[0]
            perm = rng.permutation(cls_idx).tolist()
            per_class_order[cls_id] = [int(i) for i in perm]

        # Nested stratified subsets: 10-shot is a strict subset of 50-shot, which is a subset of 500-shot
        for shot in [10, 50, 500]:
            picked: list[int] = []
            for cls_id in range(10):
                picked.extend(per_class_order[cls_id][:shot])
            shots_map[f"shot_{shot}"] = sorted(picked)

        labeled_meta = {
            "dataset": "STL-10",
            "seed": seed,
            "num_classes": 10,
            "class_names": STL10_CLASSES,
            "total_train": len(train_ds),
            "total_test": len(test_ds),
            "shots": shots_map,
        }
        save_json(labeled_meta, labeled_path)

    return unlabeled_meta, labeled_meta


def load_stl10_unlabeled_loader(
    data_root: str | Path,
    unlabeled_split_path: str | Path,
    transform: Any,
    batch_size: int = 256,
    num_workers: int = 4,
    seed: int = 42,
    drop_last: bool = True,
) -> DataLoader:
    base_ds = datasets.STL10(root=str(Path(data_root).resolve()), split="unlabeled", download=False, transform=transform)
    meta = load_json(unlabeled_split_path)
    subset = Subset(base_ds, meta["indices"])
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
        persistent_workers=(num_workers > 0),
    )


def load_stl10_labeled_loaders(
    data_root: str | Path,
    labeled_split_path: str | Path,
    shot: int,
    train_transform: Any,
    eval_transform: Any,
    batch_size: int = 128,
    num_workers: int = 4,
    seed: int = 42,
    shuffle_train: bool = True,
) -> tuple[DataLoader, DataLoader]:
    root = str(Path(data_root).resolve())
    meta = load_json(labeled_split_path)
    indices = meta["shots"][f"shot_{shot}"]
    train_base = datasets.STL10(root=root, split="train", download=False, transform=train_transform)
    test_ds = datasets.STL10(root=root, split="test", download=False, transform=eval_transform)
    train_sub = Subset(train_base, indices)

    train_loader = DataLoader(
        train_sub,
        batch_size=min(batch_size, len(train_sub)),
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, test_loader


class MVTecAnomalyDataset(Dataset):
    """Optional MVTec AD category loader (train/good + test/{good,defect_*})."""

    def __init__(self, category_dir: str | Path, split: str = "test", transform: Any = None) -> None:
        self.category_dir = Path(category_dir).resolve()
        self.transform = transform
        self.samples: list[tuple[Path, int, str]] = []  # (path, is_anomaly, defect_name)
        exts = {".png", ".jpg", ".jpeg", ".bmp"}

        if split == "train":
            good_dir = self.category_dir / "train" / "good"
            for p in sorted(good_dir.iterdir()):
                if p.suffix.lower() in exts:
                    self.samples.append((p, 0, "good"))
        elif split == "test":
            test_dir = self.category_dir / "test"
            for sub in sorted(d for d in test_dir.iterdir() if d.is_dir()):
                is_anom = 0 if sub.name == "good" else 1
                for p in sorted(sub.iterdir()):
                    if p.suffix.lower() in exts:
                        self.samples.append((p, is_anom, sub.name))
        else:
            raise ValueError(f"Invalid split: {split!r}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        path, label, _ = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, label
