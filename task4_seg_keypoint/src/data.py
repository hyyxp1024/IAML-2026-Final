"""COCO 2017 person subset preparation (2000 train / 500 val), Segmentation & Keypoint Datasets.

Downloads only annotations_trainval2017.zip (241 MB) and selectively fetches the 2,500 filtered
person images (~400 MB total instead of the full 19 GB COCO 2017 zip), or reuses a local COCO dir.
"""

from __future__ import annotations

import concurrent.futures
import math
import shutil
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from tqdm import tqdm

from shared.io_utils import ensure_dir, load_json, save_json

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# 8 symmetric Left/Right keypoint swap pairs for horizontal flip augmentation
COCO_FLIP_PAIRS: list[tuple[int, int]] = [
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
]

# 16 anatomical skeleton edges for Bone Loss
COCO_SKELETON_BONES: list[tuple[int, int]] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

COCO_OKS_SIGMAS = np.array(
    [0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089],
    dtype=np.float32,
)


def _download_file(url: str, dest: Path, desc: str = "", retries: int = 5, timeout: int = 60) -> Path:
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    ensure_dir(dest.parent)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                with part.open("wb") as f, tqdm(
                    total=total if total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    desc=desc or dest.name,
                    disable=(not desc),
                ) as pbar:
                    while True:
                        chunk = resp.read(1024 * 128)
                        if not chunk:
                            break
                        f.write(chunk)
                        pbar.update(len(chunk))
            shutil.move(str(part), str(dest))
            return dest
        except Exception as e:
            last_err = e
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
            if attempt < retries:
                time.sleep(min(15.0, 1.5 * (2 ** (attempt - 1))))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def ensure_coco_annotations(data_root: Path, ann_zip: Path | None = None) -> Path:
    """Ensure annotations/{instances,person_keypoints}_{train,val}2017.json exist."""
    ann_dir = data_root / "annotations"
    needed = [
        "instances_train2017.json",
        "instances_val2017.json",
        "person_keypoints_train2017.json",
        "person_keypoints_val2017.json",
    ]
    if all((ann_dir / f).is_file() for f in needed):
        return ann_dir

    zip_path = ann_zip if (ann_zip and ann_zip.is_file()) else (data_root / "annotations_trainval2017.zip")
    if not zip_path.is_file():
        print(f"[COCO2017] Downloading annotations_trainval2017.zip (~241 MB) -> {zip_path}")
        _download_file(COCO_ANN_URL, zip_path, desc="annotations_trainval2017.zip")

    print(f"[COCO2017] Extracting {needed} from {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for f in needed:
            member = f"annotations/{f}"
            if member in zf.namelist():
                zf.extract(member, path=data_root)
    return ann_dir


def _has_valid_segmentation(seg: Any) -> bool:
    if isinstance(seg, list):
        return len(seg) > 0 and any(isinstance(poly, list) and len(poly) >= 6 for poly in seg)
    if isinstance(seg, dict):
        return "counts" in seg and "size" in seg
    return False


def _filter_coco_person_split(
    inst_json: Path,
    kp_json: Path,
    split_name: str,
    target_images: int,
    min_visible_kpts: int,
    min_area: float,
    seed: int,
    exclude_crowd_images: bool = True,
) -> list[dict[str, Any]]:
    """Select images containing >=1 keypoint-eligible person while preserving ALL non-crowd persons for segmentation.

    Separates:
      - `kp_persons`: non-crowd persons meeting area >= min_area and >= min_visible_kpts (for single-person pose)
      - `seg_persons`: ALL non-crowd person annotations in the image from instances_*.json (for full-image
        foreground/background segmentation GT and SAM prompts, avoiding marking other people as background).
    Optionally excludes images containing `person iscrowd=1` regions (default True) for clean binary masks.
    """
    inst_data = load_json(inst_json)
    kp_data = load_json(kp_json)

    valid_inst_mask_ids: set[int] = set()
    all_seg_persons_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    crowd_segs_by_img: dict[int, list[Any]] = defaultdict(list)

    for a in inst_data["annotations"]:
        if int(a["category_id"]) != 1:
            continue
        img_id = int(a["image_id"])
        seg = a.get("segmentation")
        if int(a.get("iscrowd", 0)) == 1:
            if _has_valid_segmentation(seg):
                crowd_segs_by_img[img_id].append(seg)
            else:
                crowd_segs_by_img[img_id].append(None)
            continue
        if _has_valid_segmentation(seg):
            ann_id = int(a["id"])
            valid_inst_mask_ids.add(ann_id)
            all_seg_persons_by_img[img_id].append(
                {
                    "ann_id": ann_id,
                    "bbox": [round(float(v), 2) for v in a["bbox"]],
                    "area": round(float(a.get("area", 0.0)), 2),
                    "segmentation": seg,
                }
            )

    img_meta = {int(im["id"]): im for im in kp_data["images"]}
    kp_persons_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for a in kp_data["annotations"]:
        if int(a["category_id"]) != 1 or int(a.get("iscrowd", 0)) != 0:
            continue
        if int(a["id"]) not in valid_inst_mask_ids:
            continue
        if not _has_valid_segmentation(a.get("segmentation")):
            continue
        if float(a.get("area", 0.0)) < min_area:
            continue
        kps = a.get("keypoints", [])
        if len(kps) != 51:
            continue
        vis_cnt = sum(1 for i in range(2, 51, 3) if kps[i] > 0)
        if vis_cnt < min_visible_kpts:
            continue
        kp_persons_by_img[int(a["image_id"])].append(
            {
                "ann_id": int(a["id"]),
                "bbox": [round(float(v), 2) for v in a["bbox"]],
                "area": round(float(a["area"]), 2),
                "num_keypoints": int(vis_cnt),
                "keypoints": [round(float(v), 2) for v in kps],
                "segmentation": a["segmentation"],
            }
        )

    cand_img_ids: list[int] = []
    for img_id in sorted(kp_persons_by_img.keys()):
        if exclude_crowd_images and img_id in crowd_segs_by_img:
            continue
        if not all_seg_persons_by_img.get(img_id):
            continue
        cand_img_ids.append(img_id)

    rng = np.random.default_rng(seed)
    n_pick = min(target_images, len(cand_img_ids))
    picked_ids = sorted(int(i) for i in rng.choice(cand_img_ids, size=n_pick, replace=False))

    records: list[dict[str, Any]] = []
    for img_id in picked_ids:
        im = img_meta[img_id]
        crowd_segs = [s for s in crowd_segs_by_img.get(img_id, []) if s is not None]
        records.append(
            {
                "image_id": img_id,
                "split": split_name,
                "file_name": im["file_name"],
                "coco_url": im.get("coco_url", f"http://images.cocodataset.org/{split_name}/{im['file_name']}"),
                "width": int(im["width"]),
                "height": int(im["height"]),
                "kp_persons": kp_persons_by_img[img_id],
                "seg_persons": all_seg_persons_by_img[img_id],
                "crowd_segmentations": crowd_segs,
            }
        )
    return records


def _download_subset_images(records: list[dict[str, Any]], images_root: Path, max_workers: int = 8) -> None:
    """Download only the filtered subset JPGs (reuses existing files cleanly)."""
    tasks: list[tuple[str, Path]] = []
    for r in records:
        dest = images_root / r["split"] / r["file_name"]
        if not dest.is_file() or dest.stat().st_size < 1024:
            tasks.append((r["coco_url"], dest))

    if not tasks:
        print(f"[COCO2017] All {len(records)} subset images already present under {images_root}")
        return

    print(f"[COCO2017] Downloading {len(tasks)} filtered person images into {images_root} ...")
    failed: list[str] = []

    def _worker(item: tuple[str, Path]) -> None:
        url, dst = item
        try:
            _download_file(url, dst, desc="")
        except Exception as e:
            failed.append(f"{url}: {e}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(tqdm(pool.map(_worker, tasks), total=len(tasks), desc="COCO person images"))

    if failed:
        raise RuntimeError(f"Failed to download {len(failed)} images (first error: {failed[0]})")


def prepare_coco_person_subset(
    data_root: str | Path,
    split_path: str | Path,
    n_train: int = 2000,
    n_val: int = 500,
    min_visible_kpts: int = 8,
    min_area: float = 1024.0,
    seed: int = 42,
    ann_zip: str | Path | None = None,
    download_images: bool = True,
    exclude_crowd_images: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build deterministic COCO 2017 person subset (2000 train / 500 val) with full seg masks + 17 keypoints."""
    data_root_p = ensure_dir(Path(data_root).resolve())
    split_p = Path(split_path).resolve()

    if split_p.is_file() and not overwrite:
        manifest = load_json(split_p)
    else:
        ann_dir = ensure_coco_annotations(data_root_p, ann_zip=Path(ann_zip) if ann_zip else None)
        train_recs = _filter_coco_person_split(
            ann_dir / "instances_train2017.json",
            ann_dir / "person_keypoints_train2017.json",
            split_name="train2017",
            target_images=n_train,
            min_visible_kpts=min_visible_kpts,
            min_area=min_area,
            seed=seed,
            exclude_crowd_images=exclude_crowd_images,
        )
        val_recs = _filter_coco_person_split(
            ann_dir / "instances_val2017.json",
            ann_dir / "person_keypoints_val2017.json",
            split_name="val2017",
            target_images=n_val,
            min_visible_kpts=min_visible_kpts,
            min_area=min_area,
            seed=seed + 1,
            exclude_crowd_images=exclude_crowd_images,
        )

        # Anti-leakage guarantee
        tr_ids = {r["image_id"] for r in train_recs}
        va_ids = {r["image_id"] for r in val_recs}
        assert tr_ids.isdisjoint(va_ids), "Train/val image_id overlap detected!"

        manifest = {
            "dataset": "COCO-2017-Person-SegKP",
            "seed": seed,
            "filter_criteria": {
                "category": "person (id=1)",
                "exclude_crowd_person_images": exclude_crowd_images,
                "require_valid_segmentation_in_instances_json": True,
                "kp_min_visible_keypoints": min_visible_kpts,
                "kp_min_person_area_px2": min_area,
                "seg_mask_includes_all_noncrowd_persons": True,
            },
            "num_train_images": len(train_recs),
            "num_val_images": len(val_recs),
            "num_train_kp_persons": sum(len(r["kp_persons"]) for r in train_recs),
            "num_val_kp_persons": sum(len(r["kp_persons"]) for r in val_recs),
            "num_train_seg_persons": sum(len(r["seg_persons"]) for r in train_recs),
            "num_val_seg_persons": sum(len(r["seg_persons"]) for r in val_recs),
            "train": train_recs,
            "val": val_recs,
        }
        save_json(manifest, split_p, indent=None)

    if download_images:
        _download_subset_images(manifest["train"] + manifest["val"], images_root=data_root_p / "images")

    return manifest


def _decode_seg_item(seg: Any, height: int, width: int) -> np.ndarray:
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, height, width)
        rle = mask_utils.merge(rles)
    else:
        rle = seg
    m = mask_utils.decode(rle)
    if m.ndim == 3:
        m = m.any(axis=2).astype(np.uint8)
    return (m > 0).astype(np.uint8)


def decode_person_union_mask(
    persons: list[dict[str, Any]],
    height: int,
    width: int,
    crowd_segmentations: list[Any] | None = None,
) -> np.ndarray:
    """Decode and merge all non-crowd person masks into (H, W) uint8 (1=person, 0=bg, 255=crowd ignore)."""
    union = np.zeros((height, width), dtype=np.uint8)
    for p in persons:
        union = np.maximum(union, _decode_seg_item(p["segmentation"], height, width))
    out = (union > 0).astype(np.uint8)
    if crowd_segmentations:
        crowd = np.zeros((height, width), dtype=np.uint8)
        for seg in crowd_segmentations:
            crowd = np.maximum(crowd, _decode_seg_item(seg, height, width))
        # Mark crowd-only pixels as ignore_index=255 (never overriding explicit non-crowd person pixels)
        out[(crowd > 0) & (out == 0)] = 255
    return out


def decode_single_person_mask(person: dict[str, Any], height: int, width: int) -> np.ndarray:
    return decode_person_union_mask([person], height, width)


class CocoPersonSegDataset(Dataset):
    """Binary person foreground/background semantic segmentation dataset using ALL non-crowd persons."""

    def __init__(
        self,
        manifest_records: list[dict[str, Any]],
        images_root: str | Path,
        img_size: int = 256,
        is_train: bool = True,
    ) -> None:
        self.records = manifest_records
        self.images_root = Path(images_root).resolve()
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img_path = self.images_root / rec["split"] / rec["file_name"]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        seg_persons = rec.get("seg_persons", rec.get("persons", []))
        mask_np = decode_person_union_mask(
            seg_persons,
            rec["height"],
            rec["width"],
            crowd_segmentations=rec.get("crowd_segmentations"),
        )
        mask = Image.fromarray(mask_np, mode="L")

        if self.is_train:
            if torch.rand(1).item() < 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)
            if torch.rand(1).item() < 0.5:
                # Random scale-crop preserving foreground structure
                scale = float(torch.empty(1).uniform_(0.75, 1.0).item())
                w, h = img.size
                cw, ch = int(w * scale), int(h * scale)
                left = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())
                top = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
                img = TF.crop(img, top, left, ch, cw)
                mask = TF.crop(mask, top, left, ch, cw)

        img = TF.resize(img, [self.img_size, self.img_size], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.img_size, self.img_size], interpolation=TF.InterpolationMode.NEAREST)

        img_t = TF.normalize(TF.to_tensor(img), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mask_arr = np.asarray(mask, dtype=np.int64)
        # Preserve ignore_index=255 while mapping valid foreground pixels to 1 and background to 0
        mask_out = np.where(mask_arr == 255, 255, (mask_arr > 0).astype(np.int64))
        mask_t = torch.from_numpy(mask_out)
        return img_t, mask_t


def _generate_gaussian_heatmaps(
    kpts_xy: np.ndarray,
    kpts_vis: np.ndarray,
    hm_h: int = 64,
    hm_w: int = 48,
    in_h: int = 256,
    in_w: int = 192,
    sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (17, hm_h, hm_w) 2D Gaussian heatmaps and (17,) visibility weights."""
    num_k = len(kpts_xy)
    heatmaps = np.zeros((num_k, hm_h, hm_w), dtype=np.float32)
    weights = np.zeros((num_k,), dtype=np.float32)

    stride_x = in_w / float(hm_w)
    stride_y = in_h / float(hm_h)
    yy, xx = np.meshgrid(np.arange(hm_h, dtype=np.float32), np.arange(hm_w, dtype=np.float32), indexing="ij")

    for k in range(num_k):
        if kpts_vis[k] <= 0:
            continue
        mu_x = kpts_xy[k, 0] / stride_x
        mu_y = kpts_xy[k, 1] / stride_y
        if mu_x < 0 or mu_x >= hm_w or mu_y < 0 or mu_y >= hm_h:
            continue
        heatmaps[k] = np.exp(-((xx - mu_x) ** 2 + (yy - mu_y) ** 2) / (2.0 * sigma * sigma))
        weights[k] = 1.0
    return heatmaps, weights


class CocoSinglePersonKeypointDataset(Dataset):
    """Top-down single-person 17-keypoint dataset cropped from the exact same 2000/500 subset."""

    def __init__(
        self,
        manifest_records: list[dict[str, Any]],
        images_root: str | Path,
        in_h: int = 256,
        in_w: int = 192,
        hm_h: int = 64,
        hm_w: int = 48,
        sigma: float = 2.0,
        is_train: bool = True,
        use_flip_swap: bool = True,
    ) -> None:
        self.images_root = Path(images_root).resolve()
        self.in_h = in_h
        self.in_w = in_w
        self.hm_h = hm_h
        self.hm_w = hm_w
        self.sigma = sigma
        self.is_train = is_train
        self.use_flip_swap = use_flip_swap

        self.instances: list[dict[str, Any]] = []
        for rec in manifest_records:
            kp_persons = rec.get("kp_persons", rec.get("persons", []))
            for p in kp_persons:
                self.instances.append(
                    {
                        "image_id": rec["image_id"],
                        "split": rec["split"],
                        "file_name": rec["file_name"],
                        "bbox": p["bbox"],
                        "area": p["area"],
                        "keypoints": p["keypoints"],
                    }
                )

    def __len__(self) -> int:
        return len(self.instances)

    def _compute_crop_affine(
        self, bbox: list[float], scale_jitter: float = 1.0, rot_deg: float = 0.0
    ) -> tuple[np.ndarray, float]:
        x, y, bw, bh = bbox
        cx = x + 0.5 * bw
        cy = y + 0.5 * bh
        # Enforce 4:3 aspect ratio matching (256, 192) with 1.25x padding around person box
        aspect = self.in_w / float(self.in_h)
        w = max(bw, bh * aspect) * 1.25 * scale_jitter
        h = w / aspect

        rad = math.radians(rot_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        src = np.array(
            [
                [cx, cy],
                [cx + 0.5 * w * cos_a, cy + 0.5 * w * sin_a],
                [cx - 0.5 * h * sin_a, cy + 0.5 * h * cos_a],
            ],
            dtype=np.float32,
        )
        dst = np.array(
            [
                [0.5 * self.in_w, 0.5 * self.in_h],
                [self.in_w, 0.5 * self.in_h],
                [0.5 * self.in_w, self.in_h],
            ],
            dtype=np.float32,
        )
        mat = cv2.getAffineTransform(src, dst)
        return mat, float(w * h)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        inst = self.instances[idx]
        img_path = self.images_root / inst["split"] / inst["file_name"]
        with Image.open(img_path) as im:
            img_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        scale_j = float(torch.empty(1).uniform_(0.85, 1.15).item()) if self.is_train else 1.0
        rot_deg = float(torch.empty(1).uniform_(-25.0, 25.0).item()) if self.is_train else 0.0
        mat, crop_area = self._compute_crop_affine(inst["bbox"], scale_jitter=scale_j, rot_deg=rot_deg)
        inv_mat = cv2.invertAffineTransform(mat).astype(np.float32)

        crop = cv2.warpAffine(img_rgb, mat, (self.in_w, self.in_h), flags=cv2.INTER_LINEAR, borderValue=(124, 116, 104))

        kps_raw = np.asarray(inst["keypoints"], dtype=np.float32).reshape(17, 3)
        orig_kpts_xy = kps_raw[:, :2].copy()
        kpts_xy = orig_kpts_xy.copy()
        kpts_vis = (kps_raw[:, 2] > 0).astype(np.float32)

        # Apply exact same affine transform to keypoints
        ones = np.ones((17, 1), dtype=np.float32)
        kpts_h = np.concatenate([kpts_xy, ones], axis=1)
        kpts_xy = (kpts_h @ mat.T).astype(np.float32)

        # Symmetric horizontal flip + Left/Right keypoint channel swap augmentation
        if self.is_train and self.use_flip_swap and torch.rand(1).item() < 0.5:
            crop = np.ascontiguousarray(crop[:, ::-1, :])
            kpts_xy[:, 0] = (self.in_w - 1.0) - kpts_xy[:, 0]
            for l_idx, r_idx in COCO_FLIP_PAIRS:
                kpts_xy[[l_idx, r_idx]] = kpts_xy[[r_idx, l_idx]]
                kpts_vis[[l_idx, r_idx]] = kpts_vis[[r_idx, l_idx]]

        # Invalidate keypoints pushed outside crop frame
        in_bounds = (kpts_xy[:, 0] >= 0) & (kpts_xy[:, 0] < self.in_w) & (kpts_xy[:, 1] >= 0) & (kpts_xy[:, 1] < self.in_h)
        kpts_vis = kpts_vis * in_bounds.astype(np.float32)

        heatmaps, weights = _generate_gaussian_heatmaps(
            kpts_xy, kpts_vis, hm_h=self.hm_h, hm_w=self.hm_w, in_h=self.in_h, in_w=self.in_w, sigma=self.sigma
        )

        # Normalized coordinates in [0, 1] for Direct Regression & Bone Loss
        coords_norm = np.stack([kpts_xy[:, 0] / float(self.in_w), kpts_xy[:, 1] / float(self.in_h)], axis=-1).astype(np.float32)

        img_t = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
        img_t = TF.normalize(img_t, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        return {
            "image": img_t,
            "heatmaps": torch.from_numpy(heatmaps),
            "coords_norm": torch.from_numpy(coords_norm),
            "coords_px": torch.from_numpy(kpts_xy),
            "orig_coords_px": torch.from_numpy(orig_kpts_xy),
            "orig_bbox": torch.tensor(inst["bbox"], dtype=torch.float32),
            "inv_mat": torch.from_numpy(inv_mat),
            "weights": torch.from_numpy(weights),
            "crop_area": torch.tensor(crop_area, dtype=torch.float32),
            "orig_area": torch.tensor(float(inst["area"]), dtype=torch.float32),
        }
