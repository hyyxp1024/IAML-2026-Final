"""Download STL-10 and create deterministic unlabeled (30k) and 10/50/500-shot labeled splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task2_ssl_anomaly.src.data import prepare_stl10_splits  # noqa: E402

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "stl10"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "task2_ssl_anomaly" / "splits"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="Prepare STL-10 dataset and deterministic splits (Task 2)")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--splits-dir", type=str, default=str(DEFAULT_SPLITS_DIR))
    p.add_argument("--unlabeled-size", type=int, default=30000, help="20000-50000 recommended (or 100000 full)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    u_meta, l_meta = prepare_stl10_splits(
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        unlabeled_size=args.unlabeled_size,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(
        f"[Task2 Prepare] STL-10 ready under {args.data_root}\n"
        f"                Unlabeled subset: {u_meta['selected_unlabeled']} / {u_meta['total_unlabeled']} (seed={u_meta['seed']})\n"
        f"                Labeled train={l_meta['total_train']}, test={l_meta['total_test']} | "
        f"shots={{k: len(v) for k, v in l_meta['shots'].items()}}"
    )


if __name__ == "__main__":
    main()
