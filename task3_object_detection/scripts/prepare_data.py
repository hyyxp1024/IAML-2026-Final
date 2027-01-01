"""Download PASCAL VOC 2007 and convert to unified COCO JSON + YOLO dataset format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task3_object_detection.src.data import (  # noqa: E402
    convert_voc2007_to_coco_and_yolo,
    download_and_extract_voc2007,
)

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "voc2007"
DEFAULT_SPLIT_MANIFEST = PROJECT_ROOT / "task3_object_detection" / "splits" / "voc2007_train_val_seed42.json"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="Prepare PASCAL VOC 2007 train/val/test splits for Task 3")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-manifest", type=str, default=str(DEFAULT_SPLIT_MANIFEST))
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--archive-dir", type=str, default=None, help="Optional folder containing VOCtrainval/VOCtest tar files")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    voc_dir = download_and_extract_voc2007(args.data_root, archive_dir=args.archive_dir)
    paths = convert_voc2007_to_coco_and_yolo(
        voc_dir,
        out_root=args.data_root,
        val_ratio=args.val_ratio,
        seed=args.seed,
        split_manifest_path=args.split_manifest,
        overwrite=args.overwrite,
    )
    print(f"[Task3 Prepare] Ready: {paths}")


if __name__ == "__main__":
    main()
