"""Prepare COCO 2017 person subset (2000 train / 500 val) with valid masks and 17 keypoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task4_seg_keypoint.src.data import prepare_coco_person_subset  # noqa: E402

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "coco2017_person"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task4_seg_keypoint" / "splits" / "coco_person_2000_500_seed42.json"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="Filter & download COCO 2017 person subset for Task 4")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-val", type=int, default=500)
    p.add_argument("--min-visible-kpts", type=int, default=8)
    p.add_argument("--min-area", type=float, default=1024.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ann-zip", type=str, default=None, help="Optional local annotations_trainval2017.zip")
    p.add_argument("--no-download-images", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    manifest = prepare_coco_person_subset(
        data_root=args.data_root,
        split_path=args.split_path,
        n_train=args.n_train,
        n_val=args.n_val,
        min_visible_kpts=args.min_visible_kpts,
        min_area=args.min_area,
        seed=args.seed,
        ann_zip=args.ann_zip,
        download_images=not args.no_download_images,
        overwrite=args.overwrite,
    )
    print(
        f"[Task4 Prepare] Ready: train={manifest['num_train_images']} imgs "
        f"(kp_persons={manifest.get('num_train_kp_persons', manifest.get('num_train_persons'))}, "
        f"seg_persons={manifest.get('num_train_seg_persons', manifest.get('num_train_persons'))}) "
        f"| val={manifest['num_val_images']} imgs "
        f"(kp_persons={manifest.get('num_val_kp_persons', manifest.get('num_val_persons'))}, "
        f"seg_persons={manifest.get('num_val_seg_persons', manifest.get('num_val_persons'))}) -> {args.split_path}"
    )


if __name__ == "__main__":
    main()
