"""Imagenette-320px dataset preparation, deterministic 20% split, and DataLoaders."""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from shared.io_utils import ensure_dir, load_json, save_json
from shared.seed import make_generator, seed_worker

IMAGENETTE_320_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
IMAGENETTE_ARCHIVE_NAME = "imagenette2-320.tgz"
IMAGENETTE_DIR_NAME = "imagenette2-320"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGENETTE_WNID_TO_NAME: dict[str, str] = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def audit_imagenet_pretrain_overlap(
    train_samples: list[tuple[str, int]],
    val_samples: list[tuple[str, int]],
    subset_samples: list[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """Audit overlap between Imagenette splits and ImageNet-1k training vs validation filenames.

    Per fastai/imagenette issue #47, Imagenette's val split contains mostly n*_*.JPEG images drawn
    from the ImageNet-1k training set (~96.6%), with only 134 ILSVRC2012_val_* images in val
    and 366 ILSVRC2012_val_* images in train (500 total across the 10 classes).
    """
    def _count(samples: list[tuple[str, int]]) -> dict[str, Any]:
        total = len(samples)
        ilsvrc_val = sum(1 for p, _ in samples if Path(p).name.startswith("ILSVRC2012_val_"))
        in1k_train = sum(1 for p, _ in samples if Path(p).name.startswith("n"))
        other = total - ilsvrc_val - in1k_train
        return {
            "total": total,
            "ilsvrc2012_val_unseen": ilsvrc_val,
            "in1k_train_overlap": in1k_train,
            "other": other,
            "in1k_train_overlap_pct": round(100.0 * in1k_train / max(1, total), 2),
        }

    out: dict[str, Any] = {
        "note": "Imagenette official val overlaps ~96.6% with ImageNet-1k train (fastai/imagenette#47).",
        "train_full": _count(train_samples),
        "val": _count(val_samples),
    }
    if subset_samples is not None:
        out["train_subset"] = _count(subset_samples)
    return out


def _scan_split_folder(dataset_dir: Path, split: str) -> tuple[list[tuple[str, int]], list[str]]:
    """Scan train/ or val/ deterministically into (relative_posix_path, class_idx) pairs."""
    split_dir = dataset_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Expected split directory not found: {split_dir}")

    wnids = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
    if len(wnids) != 10:
        raise ValueError(f"Expected 10 class directories under {split_dir}, found {len(wnids)}")

    samples: list[tuple[str, int]] = []
    for class_idx, wnid in enumerate(wnids):
        cls_dir = split_dir / wnid
        files = sorted(p for p in cls_dir.iterdir() if _is_image_file(p))
        for img_path in files:
            rel_posix = img_path.relative_to(dataset_dir).as_posix()
            samples.append((rel_posix, class_idx))
    return samples, wnids


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    """Safely extract tar archive preventing path traversal."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            member_path = (dest_dir / member.name).resolve()
            if not str(member_path).startswith(str(dest_resolved)):
                raise RuntimeError(f"Unsafe tar member path detected: {member.name}")
        tar.extractall(path=dest_dir, members=members)


def download_and_extract_imagenette(
    data_root: str | Path,
    url: str = IMAGENETTE_320_URL,
    archive_path: str | Path | None = None,
) -> Path:
    """Ensure Imagenette-320px exists under data_root/imagenette2-320."""
    data_root = ensure_dir(Path(data_root).resolve())
    dataset_dir = data_root / IMAGENETTE_DIR_NAME
    if (dataset_dir / "train").is_dir() and (dataset_dir / "val").is_dir():
        train_samples, _ = _scan_split_folder(dataset_dir, "train")
        val_samples, _ = _scan_split_folder(dataset_dir, "val")
        if len(train_samples) > 9000 and len(val_samples) > 3500:
            return dataset_dir

    tar_file = Path(archive_path) if archive_path is not None else (data_root / IMAGENETTE_ARCHIVE_NAME)
    if not tar_file.is_file():
        part_file = tar_file.with_suffix(tar_file.suffix + ".part")
        print(f"[Data] Downloading Imagenette-320px from {url} -> {tar_file}")
        with urllib.request.urlopen(url, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            with part_file.open("wb") as out_f, tqdm(
                total=total if total > 0 else None,
                unit="B",
                unit_scale=True,
                desc="imagenette2-320.tgz",
            ) as pbar:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    pbar.update(len(chunk))
        shutil.move(str(part_file), str(tar_file))

    print(f"[Data] Extracting {tar_file} -> {data_root}")
    _safe_extract_tar(tar_file, data_root)

    if not (dataset_dir / "train").is_dir() or not (dataset_dir / "val").is_dir():
        raise RuntimeError(f"Extraction succeeded but {dataset_dir}/{{train,val}} not found.")
    return dataset_dir


def generate_stratified_split(
    dataset_dir: str | Path,
    split_path: str | Path,
    ratio: float = 0.2,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create and persist a deterministic stratified 20% subset of Imagenette train."""
    dataset_dir = Path(dataset_dir)
    split_path = Path(split_path)
    if split_path.is_file() and not overwrite:
        return load_json(split_path)

    train_samples, train_wnids = _scan_split_folder(dataset_dir, "train")
    val_samples, val_wnids = _scan_split_folder(dataset_dir, "val")
    if train_wnids != val_wnids:
        raise ValueError(f"Train/val class folders mismatch: {train_wnids} vs {val_wnids}")

    # Strict anti-leakage verification: filenames across train and val must be disjoint.
    train_names = {Path(p).name for p, _ in train_samples}
    val_names = {Path(p).name for p, _ in val_samples}
    overlap = train_names.intersection(val_names)
    if overlap:
        raise RuntimeError(f"Data leakage detected between train and val ({len(overlap)} overlapping files)!")

    labels = [y for _, y in train_samples]
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=ratio, random_state=seed)
    subset_indices, _ = next(splitter.split(train_samples, labels))
    subset_indices = sorted(int(i) for i in subset_indices)
    subset_samples = [train_samples[i] for i in subset_indices]

    per_class_full: dict[str, int] = {w: 0 for w in train_wnids}
    per_class_subset: dict[str, int] = {w: 0 for w in train_wnids}
    for _, y in train_samples:
        per_class_full[train_wnids[y]] += 1
    for _, y in subset_samples:
        per_class_subset[train_wnids[y]] += 1

    payload: dict[str, Any] = {
        "dataset": IMAGENETTE_DIR_NAME,
        "seed": seed,
        "ratio": ratio,
        "num_classes": len(train_wnids),
        "wnids": train_wnids,
        "class_names": [IMAGENETTE_WNID_TO_NAME.get(w, w) for w in train_wnids],
        "total_train": len(train_samples),
        "subset_train": len(subset_samples),
        "total_val": len(val_samples),
        "pretrain_overlap_audit": audit_imagenet_pretrain_overlap(train_samples, val_samples, subset_samples),
        "per_class_full": per_class_full,
        "per_class_subset": per_class_subset,
        "subset_samples": [{"rel_path": p, "label": y} for p, y in subset_samples],
    }
    save_json(payload, split_path)
    return payload


class ImagenetteSubsetDataset(Dataset):
    """Picklable RGB image dataset backed by relative paths under imagenette2-320."""

    def __init__(
        self,
        dataset_dir: str | Path,
        samples: list[tuple[str, int]],
        wnids: list[str],
        transform: Any = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.samples = samples
        self.wnids = wnids
        self.class_names = [IMAGENETTE_WNID_TO_NAME.get(w, w) for w in wnids]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        rel_path, label = self.samples[index]
        img_path = self.dataset_dir / rel_path
        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB")
        if self.transform is not None:
            img_rgb = self.transform(img_rgb)
        return img_rgb, label


def build_transforms(aug_mode: str = "strong", img_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) matching experiment protocol."""
    resize_size = int(round(img_size * 256 / 224))
    eval_tf = transforms.Compose(
        [
            transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    if aug_mode == "strong":
        train_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    img_size, scale=(0.08, 1.0), interpolation=InterpolationMode.BICUBIC
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    elif aug_mode == "finetune":
        train_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    img_size, scale=(0.6, 1.0), interpolation=InterpolationMode.BICUBIC
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    elif aug_mode == "basic":
        train_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    img_size, scale=(0.08, 1.0), interpolation=InterpolationMode.BICUBIC
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    else:
        raise ValueError(f"Unknown aug_mode: {aug_mode!r}. Expected 'strong', 'finetune', or 'basic'.")

    return train_tf, eval_tf


def load_imagenette_datasets(
    dataset_dir: str | Path,
    split_path: str | Path,
    data_fraction: str = "100pct",
    aug_mode: str = "strong",
    img_size: int = 224,
) -> tuple[ImagenetteSubsetDataset, ImagenetteSubsetDataset, ImagenetteSubsetDataset, dict[str, Any]]:
    """Build (train_ds, train_clean_eval_ds, val_ds, metadata)."""
    dataset_dir = Path(dataset_dir)
    full_train_samples, wnids = _scan_split_folder(dataset_dir, "train")
    val_samples, _ = _scan_split_folder(dataset_dir, "val")

    if data_fraction == "100pct":
        train_samples = full_train_samples
    elif data_fraction == "20pct":
        split_meta = load_json(split_path)
        train_samples = [(item["rel_path"], int(item["label"])) for item in split_meta["subset_samples"]]
    else:
        raise ValueError(f"Unknown data_fraction: {data_fraction!r}. Expected '20pct' or '100pct'.")

    train_tf, eval_tf = build_transforms(aug_mode=aug_mode, img_size=img_size)
    train_ds = ImagenetteSubsetDataset(dataset_dir, train_samples, wnids, transform=train_tf)
    train_clean_ds = ImagenetteSubsetDataset(dataset_dir, train_samples, wnids, transform=eval_tf)
    val_ds = ImagenetteSubsetDataset(dataset_dir, val_samples, wnids, transform=eval_tf)

    meta = {
        "dataset": IMAGENETTE_DIR_NAME,
        "data_fraction": data_fraction,
        "aug_mode": aug_mode,
        "img_size": img_size,
        "num_classes": len(wnids),
        "wnids": wnids,
        "class_names": train_ds.class_names,
        "num_train": len(train_ds),
        "num_val": len(val_ds),
        "pretrain_overlap_audit": audit_imagenet_pretrain_overlap(full_train_samples, val_samples, train_samples),
    }
    return train_ds, train_clean_ds, val_ds, meta


def build_dataloaders(
    dataset_dir: str | Path,
    split_path: str | Path,
    data_fraction: str = "100pct",
    aug_mode: str = "strong",
    img_size: int = 224,
    batch_size: int = 64,
    eval_batch_size: int = 128,
    num_workers: int = 4,
    seed: int = 42,
    drop_last_train: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]]:
    """Build seeded train, clean-train-eval, and val DataLoaders."""
    train_ds, train_clean_ds, val_ds, meta = load_imagenette_datasets(
        dataset_dir=dataset_dir,
        split_path=split_path,
        data_fraction=data_fraction,
        aug_mode=aug_mode,
        img_size=img_size,
    )

    persistent = num_workers > 0
    pin_mem = True
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=drop_last_train,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
        persistent_workers=persistent,
    )
    train_clean_loader = DataLoader(
        train_clean_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
    )
    return train_loader, train_clean_loader, val_loader, meta
