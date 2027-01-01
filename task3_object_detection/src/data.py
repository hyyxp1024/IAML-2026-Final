"""PASCAL VOC 2007 download, unified COCO JSON / YOLO conversion, and PyTorch Datasets."""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import torch
from PIL import Image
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

VOC2007_MIRRORS: dict[str, list[str]] = {
    "VOCtrainval_06-Nov-2007.tar": [
        "https://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar",
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
    ],
    "VOCtest_06-Nov-2007.tar": [
        "https://pjreddie.com/media/files/VOCtest_06-Nov-2007.tar",
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
    ],
}


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            target = (dest_dir / m.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"Unsafe tar path: {m.name}")
        tar.extractall(path=dest_dir, members=members)


def _download_with_mirrors(filename: str, urls: list[str], dest_path: Path) -> Path:
    if dest_path.is_file() and dest_path.stat().st_size > 100_000_000:
        return dest_path
    last_err: Exception | None = None
    for url in urls:
        part = dest_path.with_suffix(dest_path.suffix + ".part")
        try:
            print(f"[VOC2007] Downloading {filename} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                with part.open("wb") as f, tqdm(
                    total=total if total > 0 else None, unit="B", unit_scale=True, desc=filename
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
            print(f"[VOC2007] Mirror failed ({url}): {e}")
    raise RuntimeError(f"All mirrors failed for {filename}. Last error: {last_err}")


def download_and_extract_voc2007(data_root: str | Path, archive_dir: str | Path | None = None) -> Path:
    """Ensure VOCdevkit/VOC2007 with both trainval and test splits exists under data_root."""
    data_root = ensure_dir(Path(data_root).resolve())
    voc_dir = data_root / "VOCdevkit" / "VOC2007"
    trainval_txt = voc_dir / "ImageSets" / "Main" / "trainval.txt"
    test_txt = voc_dir / "ImageSets" / "Main" / "test.txt"
    if trainval_txt.is_file() and test_txt.is_file():
        return voc_dir

    src_dir = Path(archive_dir).resolve() if archive_dir else data_root
    for fname, urls in VOC2007_MIRRORS.items():
        tar_path = src_dir / fname
        if not tar_path.is_file():
            tar_path = _download_with_mirrors(fname, urls, data_root / fname)
        print(f"[VOC2007] Extracting {tar_path} -> {data_root}")
        _safe_extract_tar(tar_path, data_root)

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


def convert_voc2007_to_coco_and_yolo(
    voc_dir: str | Path,
    out_root: str | Path,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Export unified COCO JSONs (trainval/test) and YOLO label directory + YAML config."""
    voc_dir = Path(voc_dir).resolve()
    out_root = ensure_dir(Path(out_root).resolve())
    coco_dir = ensure_dir(out_root / "coco_annotations")
    yolo_dir = ensure_dir(out_root / "yolo_voc2007")

    train_json = coco_dir / "voc2007_trainval.json"
    test_json = coco_dir / "voc2007_test.json"
    yolo_yaml = yolo_dir / "voc2007.yaml"

    if train_json.is_file() and test_json.is_file() and yolo_yaml.is_file() and not overwrite:
        return {"train_coco": train_json, "test_coco": test_json, "yolo_yaml": yolo_yaml}

    categories = [{"id": i + 1, "name": name, "supercategory": "voc"} for i, name in enumerate(VOC_CLASSES)]
    img_dir = voc_dir / "JPEGImages"
    ann_dir = voc_dir / "Annotations"

    # Ultralytics expects labels/ alongside images/ when using txt list files, so write a standard
    # labels folder under VOCdevkit/VOC2007/labels (ignored by git under data/) and split .txt files.
    yolo_labels_dir = ensure_dir(voc_dir / "labels")

    split_paths: dict[str, Path] = {}
    for split, target_json in [("trainval", train_json), ("test", test_json)]:
        split_file = voc_dir / "ImageSets" / "Main" / f"{split}.txt"
        img_ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]

        images_list: list[dict[str, Any]] = []
        annotations_list: list[dict[str, Any]] = []
        yolo_img_list_lines: list[str] = []
        ann_id = 1

        for idx, stem in enumerate(img_ids):
            jpg_path = img_dir / f"{stem}.jpg"
            xml_path = ann_dir / f"{stem}.xml"
            w, h, objs = _parse_voc_xml(xml_path)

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
                # For test set, mark difficult objects as iscrowd=1 so COCOeval ignores them per VOC convention.
                # For training, keep non-difficult objects cleanly in YOLO labels and annotations.
                is_diff = obj["difficult"]
                if split == "trainval" and is_diff:
                    continue
                annotations_list.append(
                    {
                        "id": ann_id,
                        "image_id": idx,
                        "category_id": obj["category_id"],
                        "bbox": obj["bbox_xywh"],
                        "area": obj["area"],
                        "iscrowd": int(is_diff) if split == "test" else 0,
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
        print(f"[VOC2007] Converted {split}: {len(images_list)} images, {len(annotations_list)} annotations -> {target_json}")

    # Ultralytics finds labels by replacing '/JPEGImages/' with '/labels/' only if folder is named 'images',
    # so create lightweight symlink/junction or explicit labels mapping? On Windows junctions need no admin,
    # or create a symlink/copy-free directory junction 'images' -> 'JPEGImages' under VOC2007!
    images_alias = voc_dir / "images"
    if not images_alias.exists():
        import subprocess
        try:
            subprocess.run(["cmd", "/c", "mklink", "/J", str(images_alias), str(img_dir)], check=True, capture_output=True)
        except Exception:
            shutil.copytree(img_dir, images_alias)

    # Rewrite YOLO txt lists to use '/images/' path so Ultralytics resolves '/labels/' automatically
    for split in ("trainval", "test"):
        list_txt = split_paths[split]
        txt = list_txt.read_text(encoding="utf-8").replace("/JPEGImages/", "/images/")
        list_txt.write_text(txt, encoding="utf-8")

    yaml_lines = [
        f"path: {yolo_dir.as_posix()}",
        f"train: {split_paths['trainval'].as_posix()}",
        f"val: {split_paths['test'].as_posix()}",
        f"test: {split_paths['test'].as_posix()}",
        f"nc: {len(VOC_CLASSES)}",
        "names:",
    ]
    for i, name in enumerate(VOC_CLASSES):
        yaml_lines.append(f"  {i}: {name}")
    yolo_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return {"train_coco": train_json, "test_coco": test_json, "yolo_yaml": yolo_yaml}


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
