"""Helpers for moving files between the Kaggle notebooks.

A notebook's output becomes the next notebook's input (Add Input -> Notebook
Output), but Kaggle mounts it under a path that depends on the notebook's name.
These helpers find files by name instead of by a hard-coded path.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")


def _drop_cache(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def unpack_outputs(root: str | Path = INPUT_ROOT) -> list[Path]:
    """Kaggle hands a large notebook output over as a single `_output_.zip`. Unpack each one once
    (to /kaggle/temp, else /tmp) and return the folders, so `find` sees the real files."""
    root = Path(root)
    if not root.exists():
        return []
    base = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else Path("/tmp")
    out = []
    for z in sorted(root.rglob("_output_.zip")):
        dest = base / "unpacked" / hashlib.sha1(str(z).encode()).hexdigest()[:10]
        if not (dest / ".done").exists():
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
            for f in dest.rglob("*"):   # the unpacked files are read once: do not let them sit in the page cache
                if f.is_file():
                    _drop_cache(f)
            (dest / ".done").write_text("ok")
        out.append(dest)
    return out


def find(pattern: str, root: str | Path = INPUT_ROOT) -> list[Path]:
    """All paths matching a glob pattern under `root` (and under unpacked notebook outputs), shortest first."""
    root = Path(root)
    roots = [root] + (unpack_outputs(root) if root == INPUT_ROOT else [])
    hits = [p for r in roots if r.exists() for p in r.rglob(pattern)]
    return sorted(hits, key=lambda p: (len(p.parts), str(p)))


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_trained_models(models_dir: str | Path, search_root: str | Path = INPUT_ROOT) -> dict:
    """Copy every model that a training notebook exported (`*_manifest_entry.json` plus the
    file it names) into `models_dir` and update `manifest.json`. A file whose SHA-256 differs
    from its entry is refused, exactly as the service would refuse it."""
    models_dir = Path(models_dir)
    manifest_path = models_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    installed = {}
    for entry_path in find("*_manifest_entry.json", search_root):
        for name, spec in json.loads(entry_path.read_text()).items():
            src = entry_path.parent / spec["file"]
            if not src.exists():
                continue
            if sha256(src) != spec["sha256"]:
                raise ValueError(f"{name}: {src} does not match its SHA-256")
            shutil.copy2(src, models_dir / spec["file"])
            manifest[name] = spec
            installed[name] = spec.get("version")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return installed
