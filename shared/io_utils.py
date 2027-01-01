"""Structured I/O helpers for saving experiment metrics cleanly."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def rel_path_str(path: str | Path, root: str | Path) -> str:
    """Return a portable POSIX path relative to root when possible (preserving symlinked subdirs)."""
    p_abs = Path(os.path.abspath(str(path)))
    r_abs = Path(os.path.abspath(str(root)))
    try:
        return p_abs.relative_to(r_abs).as_posix()
    except ValueError:
        pass
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _write_text_safe(target: Path, content: str) -> Path:
    """Write UTF-8 text atomically when supported, falling back cleanly on Windows junctions."""
    resolved = target.resolve()
    ensure_dir(resolved.parent)
    tmp = resolved.with_suffix(resolved.suffix + ".tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(resolved)
    except OSError:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        resolved.write_text(content, encoding="utf-8")
    return resolved


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Write JSON with UTF-8 encoding."""
    content = json.dumps(data, ensure_ascii=False, indent=indent)
    return _write_text_safe(Path(path), content)


def load_json(path: str | Path) -> Any:
    """Read UTF-8 JSON file."""
    with Path(path).resolve().open("r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows: Iterable[Mapping[str, Any]], path: str | Path) -> Path:
    """Write list of dicts to CSV cleanly."""
    import io

    rows_list = list(rows)
    target = Path(path).resolve()
    ensure_dir(target.parent)
    if not rows_list:
        return _write_text_safe(target, "")
    fieldnames = list(rows_list[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows_list)
    return _write_text_safe(target, buf.getvalue())
