"""PASCAL VOC 2007 download, unified COCO JSON / YOLO conversion, and PyTorch Datasets."""

from __future__ import annotations

import os
import shutil
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from tqdm import tqdm

from shared.io_utils import ensure_dir, load_json, save_json

VOC_CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

VOC_NAME_TO_ID_1BASED = {name: i + 1 for i, name in enumerate(VOC_CLASSES)}
VOC_NAME_TO_ID_0BASED = {name: i for i, name in enumerate(VOC_CLASSES)}

VOC2007_MIRRORS: dict[str, list[tuple[str, str]]] = {
    "trainval": [
        ("VOCtrainval_06-Nov-2007.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtrainval_06-Nov-2007.zip"),
        ("VOCtrainval_06-Nov-2007.tar", "https://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar"),
        ("VOCtrainval_06-Nov-2007.tar", "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar"),
    ],
    "test": [
        ("VOCtest_06-Nov-2007.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtest_06-Nov-2007.zip"),
        ("VOCtest_06-Nov-2007.tar", "https://pjreddie.com/media/files/VOCtest_06-Nov-2007.tar"),
        ("VOCtest_06-Nov-2007.tar", "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar"),
    ],
}


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.namelist():
                target = (dest_dir / member).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise RuntimeError(f"Unsafe zip path: {member}")
            zf.extractall(path=dest_dir)
    else:
        with tarfile.open(archive_path, "r:*") as tar:
            members = tar.getmembers()
            for m in members:
                target = (dest_dir / m.name).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise RuntimeError(f"Unsafe tar path: {m.name}")
            tar.extractall(path=dest_dir, members=members)


def _download_with_mirrors(
    candidates: list[tuple[str, str]],
    data_root: Path,
    src_dir: Path,
    retries_per_mirror: int = 2,
) -> Path:
    # Reuse any pre-existing valid local zip or tar archive first
    for fname, _ in candidates:
        local = src_dir / fname
        if local.is_file() and local.stat().st_size > 100_000_000:
            return local
        cached = data_root / fname
        if cached.is_file() and cached.stat().st_size > 100_000_000:
            return cached

    last_err: Exception | None = None
    for fname, url in candidates:
        dest_path = data_root / fname
        for attempt in range(1, retries_per_mirror + 1):
            part = dest_path.with_suffix(dest_path.suffix + ".part")
            try:
                print(f"[VOC2007] Downloading {fname} (attempt {attempt}/{retries_per_mirror}) from {url} ...")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=90) as resp:
                    total = int(resp.headers.get("Content-Length", 0))
                    with part.open("wb") as f, tqdm(
                        total=total if total > 0 else None, unit="B", unit_scale=True, desc=fname
                    ) as pbar:
                        while True:
                            chunk = resp.read(1024 * 256)
                            if not chunk:
                                break
                            f.write(chunk)
                            pbar.update(len(chunk))
                shutil.move(str(part), str(dest_path))
                return dest_path
            except Exception as e:
                last_err = e
                if part.exists():
                    part.unlink()
                print(f"[VOC2007] Mirror failed ({url}, attempt {attempt}): {e}")
                if attempt < retries_per_mirror:
                    time.sleep(2.0 * attempt)
    raise RuntimeError(f"All VOC2007 mirrors failed. Last error: {last_err}")


def download_and_extract_voc2007(data_root: str | Path, archive_dir: str | Path | None = None) -> Path:
    """Ensure VOCdevkit/VOC2007 with both trainval and test splits exists under data_root."""
    data_root = ensure_dir(Path(data_root).resolve())
    voc_dir = data_root / "VOCdevkit" / "VOC2007"
    trainval_txt = voc_dir / "ImageSets" / "Main" / "trainval.txt"
    test_txt = voc_dir / "ImageSets" / "Main" / "test.txt"
    if trainval_txt.is_file() and test_txt.is_file():
        return voc_dir

    src_dir = Path(archive_dir).resolve() if archive_dir else data_root
    for split_key, candidates in VOC2007_MIRRORS.items():
        archive_path = _download_with_mirrors(candidates, data_root=data_root, src_dir=src_dir)
        print(f"[VOC2007] Extracting {split_key} ({archive_path.name}) -> {data_root}")
        _safe_extract_archive(archive_path, data_root)

    if not trainval_txt.is_file() or not test_txt.is_file():
        raise RuntimeError(f"VOC2007 extraction incomplete under {voc_dir}")
    return voc_dir


def _parse_voc_xml(xml_path: Path) -> tuple[int, int, list[dict[str, Any]]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    assert size is not None
    width = int(float(size.findtext("width", "0")))
    height = int(float(size.findtext("height", "0")))
    objs: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        if name not in VOC_NAME_TO_ID_1BASED:
            continue
        difficult = int(obj.findtext("difficult", "0"))
        bnd = obj.find("bndbox")
        assert bnd is not None
        # VOC uses 1-based inclusive pixel coordinates; convert to 0-based [x1, y1, x2, y2]
        x1 = max(0.0, float(bnd.findtext("xmin", "1")) - 1.0)
        y1 = max(0.0, float(bnd.findtext("ymin", "1")) - 1.0)
        x2 = min(float(width), float(bnd.findtext("xmax", "1")))
        y2 = min(float(height), float(bnd.findtext("ymax", "1")))
        w = x2 - x1
        h = y2 - y1
        if w <= 1.0 or h <= 1.0:
            continue
        objs.append(
            {
                "name": name,
                "category_id": VOC_NAME_TO_ID_1BASED[name],
                "class_id_0based": VOC_NAME_TO_ID_0BASED[name],
                "bbox_xywh": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "area": round(w * h, 2),
                "difficult": difficult,
            }
        )
    return width, height, objs


def _split_trainval_stratified(
    img_ids: list[str],
    parsed_by_id: dict[str, tuple[int, int, list[dict[str, Any]]]],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deterministically split VOC2007 trainval into disjoint train and val using rarest-class stratification."""
    cls_freq: Counter[int] = Counter()
    for stem in img_ids:
        _, _, objs = parsed_by_id[stem]
        for o in objs:
            if not o["difficult"]:
                cls_freq[o["category_id"]] += 1

    strat_labels: list[int] = []
    for stem in img_ids:
        _, _, objs = parsed_by_id[stem]
        non_diff = [o["category_id"] for o in objs if not o["difficult"]]
        if non_diff:
            rarest = min(non_diff, key=lambda c: (cls_freq[c], c))
            strat_labels.append(rarest)
        else:
            strat_labels.append(0)

    # Ensure every stratum has >= 2 samples for StratifiedShuffleSplit; fold singleton strata into 0
    stratum_counts = Counter(strat_labels)
    safe_labels = [lbl if stratum_counts[lbl] >= 2 else 0 for lbl in strat_labels]

    if len(set(safe_labels)) >= 2 and min(Counter(safe_labels).values()) >= 2 and len(img_ids) >= 10:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        tr_idx, va_idx = next(splitter.split(img_ids, safe_labels))
        train_ids = [img_ids[int(i)] for i in sorted(tr_idx)]
        val_ids = [img_ids[int(i)] for i in sorted(va_idx)]
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(img_ids))
        n_val = max(1, int(round(len(img_ids) * val_ratio)))
        va_set = set(int(i) for i in perm[:n_val])
        val_ids = [img_ids[i] for i in range(len(img_ids)) if i in va_set]
        train_ids = [img_ids[i] for i in range(len(img_ids)) if i not in va_set]
    return train_ids, val_ids


def convert_voc2007_to_coco_and_yolo(
    voc_dir: str | Path,
    out_root: str | Path,
    val_ratio: float = 0.1,
    seed: int = 42,
    split_manifest_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Export leak-free COCO JSONs (train/val/test) and YOLO label directory + YAML config.

    Deterministically splits VOC2007 trainval (5,011 images) into train (90%) and val (10%)
    so all three detectors (YOLOv8s, Faster R-CNN, DETR) perform checkpoint selection strictly
    on val and touch VOC2007 test (4,952 images) only once for final evaluation.
    """
    voc_dir = Path(voc_dir).resolve()
    out_root = ensure_dir(Path(out_root).resolve())
    coco_dir = ensure_dir(out_root / "coco_annotations")
    yolo_dir = ensure_dir(out_root / "yolo_voc2007")

    train_json = coco_dir / "voc2007_train.json"
    val_json = coco_dir / "voc2007_val.json"
    test_json = coco_dir / "voc2007_test.json"
    yolo_yaml = yolo_dir / "voc2007.yaml"

    if (
        train_json.is_file()
        and val_json.is_file()
        and test_json.is_file()
        and yolo_yaml.is_file()
        and (split_manifest_path is None or Path(split_manifest_path).is_file())
        and not overwrite
    ):
        return {
            "train_coco": train_json,
            "val_coco": val_json,
            "test_coco": test_json,
            "yolo_yaml": yolo_yaml,
        }

    categories = [{"id": i + 1, "name": name, "supercategory": "voc"} for i, name in enumerate(VOC_CLASSES)]
    img_dir = voc_dir / "JPEGImages"
    ann_dir = voc_dir / "Annotations"
    yolo_labels_dir = ensure_dir(voc_dir / "labels")

    trainval_ids = [
        line.strip()
        for line in (voc_dir / "ImageSets" / "Main" / "trainval.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_ids = [
        line.strip()
        for line in (voc_dir / "ImageSets" / "Main" / "test.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert set(trainval_ids).isdisjoint(set(test_ids)), "VOC2007 trainval/test overlap detected!"

    parsed_trainval = {stem: _parse_voc_xml(ann_dir / f"{stem}.xml") for stem in trainval_ids}
    train_ids_raw, val_ids = _split_trainval_stratified(
        trainval_ids, parsed_trainval, val_ratio=val_ratio, seed=seed
    )
    assert set(train_ids_raw).isdisjoint(set(val_ids)), "Train/val overlap detected!"

    # Filter out train images that become empty after dropping difficult=1 objects so Faster R-CNN never drops batches
    train_ids: list[str] = []
    skipped_empty_train: list[str] = []
    for stem in train_ids_raw:
        _, _, objs = parsed_trainval[stem]
        if any(not o["difficult"] for o in objs):
            train_ids.append(stem)
        else:
            skipped_empty_train.append(stem)

    split_specs: list[tuple[str, list[str], Path]] = [
        ("train", train_ids, train_json),
        ("val", val_ids, val_json),
        ("test", test_ids, test_json),
    ]

    split_paths: dict[str, Path] = {}
    split_counts: dict[str, dict[str, int]] = {}
    for split, img_ids, target_json in split_specs:
        images_list: list[dict[str, Any]] = []
        annotations_list: list[dict[str, Any]] = []
        yolo_img_list_lines: list[str] = []
        ann_id = 1

        for idx, stem in enumerate(img_ids):
            jpg_path = img_dir / f"{stem}.jpg"
            w, h, objs = parsed_trainval[stem] if stem in parsed_trainval else _parse_voc_xml(ann_dir / f"{stem}.xml")

            images_list.append(
                {
                    "id": idx,
                    "voc_id": stem,
                    "file_name": str(jpg_path),
                    "width": w,
                    "height": h,
                }
            )
            yolo_img_list_lines.append(jpg_path.as_posix())

            yolo_lines: list[str] = []
            for obj in objs:
                # For val and test, mark difficult objects as iscrowd=1 so COCOeval ignores them per VOC convention.
                # For train, exclude difficult objects from both COCO JSON and YOLO labels.
                is_diff = obj["difficult"]
                if split == "train" and is_diff:
                    continue
                annotations_list.append(
                    {
                        "id": ann_id,
                        "image_id": idx,
                        "category_id": obj["category_id"],
                        "bbox": obj["bbox_xywh"],
                        "area": obj["area"],
                        "iscrowd": int(is_diff) if split in ("val", "test") else 0,
                    }
                )
                ann_id += 1
                if not is_diff:
                    x, y, bw, bh = obj["bbox_xywh"]
                    cx = (x + 0.5 * bw) / max(1.0, float(w))
                    cy = (y + 0.5 * bh) / max(1.0, float(h))
                    nw = bw / max(1.0, float(w))
                    nh = bh / max(1.0, float(h))
                    yolo_lines.append(
                        f"{obj['class_id_0based']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
                    )

            (yolo_labels_dir / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        save_json(
            {"info": {"description": f"PASCAL VOC 2007 {split}"}, "images": images_list, "annotations": annotations_list, "categories": categories},
            target_json,
        )
        list_txt = yolo_dir / f"{split}.txt"
        list_txt.write_text("\n".join(yolo_img_list_lines) + "\n", encoding="utf-8")
        split_paths[split] = list_txt
        split_counts[split] = {"images": len(images_list), "annotations": len(annotations_list)}
        print(f"[VOC2007] Converted {split:5s}: {len(images_list)} images, {len(annotations_list)} annotations -> {target_json}")

    # Ultralytics resolves '/labels/' automatically when image paths contain '/images/'
    images_alias = voc_dir / "images"
    if not images_alias.exists():
        if os.name == "nt":
            import subprocess
            try:
                subprocess.run(["cmd", "/c", "mklink", "/J", str(images_alias), str(img_dir)], check=True, capture_output=True)
            except Exception:
                shutil.copytree(img_dir, images_alias)
        else:
            try:
                os.symlink(img_dir, images_alias, target_is_directory=True)
            except Exception:
                shutil.copytree(img_dir, images_alias)

    for split in ("train", "val", "test"):
        list_txt = split_paths[split]
        txt = list_txt.read_text(encoding="utf-8").replace("/JPEGImages/", "/images/")
        list_txt.write_text(txt, encoding="utf-8")

    # CRITICAL: val points strictly to val.txt (held out from trainval), NEVER test.txt!
    yaml_lines = [
        f"path: {yolo_dir.as_posix()}",
        f"train: {split_paths['train'].as_posix()}",
        f"val: {split_paths['val'].as_posix()}",
        f"test: {split_paths['test'].as_posix()}",
        f"nc: {len(VOC_CLASSES)}",
        "names:",
    ]
    for i, name in enumerate(VOC_CLASSES):
        yaml_lines.append(f"  {i}: {name}")
    yolo_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    if split_manifest_path is not None:
        save_json(
            {
                "dataset": "PASCAL-VOC-2007",
                "seed": seed,
                "val_ratio": val_ratio,
                "anti_leakage_verified": True,
                "skipped_empty_train_ids": skipped_empty_train,
                "counts": split_counts,
                "train_voc_ids": train_ids,
                "val_voc_ids": val_ids,
                "num_test_ids": len(test_ids),
            },
            split_manifest_path,
        )

    return {
        "train_coco": train_json,
        "val_coco": val_json,
        "test_coco": test_json,
        "yolo_yaml": yolo_yaml,
    }


class VOCCocoDetectionDataset(Dataset):
    """Unified VOC2007 Dataset backed by our COCO JSON (supports Faster R-CNN and DETR)."""

    def __init__(self, coco_json_path: str | Path, hflip_prob: float = 0.0, return_pil: bool = False) -> None:
        data = load_json(coco_json_path)
        self.images: list[dict[str, Any]] = data["images"]
        self.anns_by_img: dict[int, list[dict[str, Any]]] = {img["id"]: [] for img in self.images}
        for ann in data["annotations"]:
            self.anns_by_img[int(ann["image_id"])].append(ann)
        self.hflip_prob = hflip_prob
        self.return_pil = return_pil

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, Any]]:
        info = self.images[index]
        img_id = int(info["id"])
        with Image.open(info["file_name"]) as im:
            img = im.convert("RGB")
        w, h = img.size
        anns = self.anns_by_img[img_id]

        boxes: list[list[float]] = []
        labels: list[int] = []
        areas: list[float] = []
        iscrowd: list[int] = []
        for a in anns:
            x, y, bw, bh = a["bbox"]
            if bw <= 1.0 or bh <= 1.0:
                continue
            boxes.append([x, y, x + bw, y + bh])
            labels.append(int(a["category_id"]))  # 1..20
            areas.append(float(a["area"]))
            iscrowd.append(int(a.get("iscrowd", 0)))

        if self.hflip_prob > 0.0 and torch.rand(1).item() < self.hflip_prob:
            img = TF.hflip(img)
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]

        if self.return_pil:
            # DETR processor expects COCO-style dict annotations with 0-based category_id and xywh
            coco_anns = []
            for b, lbl, area, cr in zip(boxes, labels, areas, iscrowd):
                coco_anns.append(
                    {
                        "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                        "category_id": lbl - 1,  # 0..19 for HuggingFace DETR
                        "area": area,
                        "iscrowd": cr,
                    }
                )
            return img, {"image_id": img_id, "orig_size": (h, w), "annotations": coco_anns}

        img_t = TF.to_tensor(img)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "area": torch.tensor(areas, dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64),
            "orig_size": (h, w),
        }
        return img_t, target
