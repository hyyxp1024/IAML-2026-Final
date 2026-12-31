"""Download Imagenette-320px and generate deterministic stratified 20% split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task1_cls_robustness.src.data import (  # noqa: E402
    IMAGENETTE_320_URL,
    download_and_extract_imagenette,
    generate_stratified_split,
)

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "task1_cls_robustness" / "splits" / "imagenette_20pct_seed42.json"


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare Imagenette-320px and stratified 20% split (Task 1)")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_PATH))
    p.add_argument("--url", type=str, default=IMAGENETTE_320_URL)
    p.add_argument("--archive-path", type=str, default=None, help="Optional local imagenette2-320.tgz path")
    p.add_argument("--ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite-split", action="store_true")
    args = p.parse_args()

    dataset_dir = download_and_extract_imagenette(
        data_root=args.data_root,
        url=args.url,
        archive_path=args.archive_path,
    )
    split_info = generate_stratified_split(
        dataset_dir=dataset_dir,
        split_path=args.split_path,
        ratio=args.ratio,
        seed=args.seed,
        overwrite=args.overwrite_split,
    )

    print(
        f"[Prepare] Dataset ready at {dataset_dir}\n"
        f"          Train full={split_info['total_train']} | Train {int(args.ratio*100)}%={split_info['subset_train']} "
        f"| Val={split_info['total_val']} | Seed={split_info['seed']}"
    )
    print("          Per-class counts (full -> subset):")
    for wnid, name in zip(split_info["wnids"], split_info["class_names"]):
        print(
            f"            {wnid} ({name:16s}): "
            f"{split_info['per_class_full'][wnid]:4d} -> {split_info['per_class_subset'][wnid]:3d}"
        )
    print(f"[Prepare] Split manifest saved -> {args.split_path}")


if __name__ == "__main__":
    main()
