"""Proof that the original OsdagBridge files are untouched.

``snapshot`` hashes every original file of the package (sources, data, build
configuration); ``verify`` re-hashes and reports added/removed/changed files.
New code added for the CLI and the optimizer is excluded, as are caches and the
JSON dumps the package itself writes into ``tools/`` during a run.

Called by: :func:`.app.cmd_integrity` (``integrity snapshot|verify``) and :func:`.api.config_meta`
(:func:`repo_root`). Core touchpoints: none (files are only read and hashed).
"""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path

from .io_utils import file_sha256, read_json, utc_timestamp, write_json

# Paths relative to the repository root
INCLUDE_DIRS = ("src/osdagbridge_core", "src/ospgrillage")
INCLUDE_FILES = ("pyproject.toml", "requirements.txt", "environment.yaml", "README.md")
EXCLUDE_GLOBS = (
    "src/osdagbridge_core/cli/plate_girder/*",          # this CLI (new)
    "src/osdagbridge_core/optimizer/*",                 # the optimizer package (new)
    "*/__pycache__/*", "*.pyc", "*.pyo",
    "src/osdagbridge_core.egg-info/*",
)


def repo_root() -> Path:
    """<repo>/src/osdagbridge_core/cli/plate_girder/integrity.py -> <repo>."""
    return Path(__file__).resolve().parents[4]


def _excluded(rel: str, extra: tuple[str, ...]) -> bool:
    """True if the repository-relative path matches one of the exclusion globs (new code, caches)."""
    return any(fnmatch.fnmatch(rel, g) for g in EXCLUDE_GLOBS + extra)


def collect(root: Path | None = None, extra_excludes: tuple[str, ...] = ()) -> dict[str, str]:
    """SHA-256 of every original file: ``{relative_path: hash}``, sorted.

    Covers ``INCLUDE_FILES`` and everything under ``INCLUDE_DIRS`` except ``EXCLUDE_GLOBS`` (the CLI and
    optimizer sub-packages, caches, build metadata) and ``extra_excludes``.
    """
    root = Path(root or repo_root())
    files: dict[str, str] = {}
    for rel in INCLUDE_FILES:
        p = root / rel
        if p.is_file():
            files[rel] = file_sha256(p)
    for d in INCLUDE_DIRS:
        base = root / d
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [x for x in dirnames if x != "__pycache__"]
            for fn in filenames:
                p = Path(dirpath) / fn
                rel = p.relative_to(root).as_posix()
                if not _excluded(rel, extra_excludes):
                    files[rel] = file_sha256(p)
    return dict(sorted(files.items()))


def snapshot(manifest: Path, root: Path | None = None) -> dict:
    """Hash the original files and write the manifest (``created``, ``root``, ``n_files``, ``files``)."""
    root = Path(root or repo_root())
    files = collect(root)
    data = {"created": utc_timestamp(), "root": str(root), "n_files": len(files),
            "excludes": list(EXCLUDE_GLOBS), "files": files}
    write_json(manifest, data)
    return data


def verify(manifest: Path, root: Path | None = None) -> dict:
    """Re-hash the files and compare with the manifest.

    Returns ``{"ok", "checked", "manifest_created", "changed", "removed", "added"}``; ``ok`` is True only if
    nothing changed, disappeared or was added.
    """
    ref = read_json(manifest)
    root = Path(root or ref.get("root") or repo_root())
    now = collect(root)
    old = ref["files"]
    changed = sorted(k for k in old if k in now and now[k] != old[k])
    removed = sorted(k for k in old if k not in now)
    added = sorted(k for k in now if k not in old)
    return {"ok": not (changed or removed or added), "checked": len(now), "manifest_created": ref.get("created"),
            "changed": changed, "removed": removed, "added": added}
