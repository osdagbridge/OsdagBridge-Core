"""Small, dependency-free I/O helpers: JSON-safe conversion, hashing, file writers.

Used by almost every CLI module and by the optimizer (``as_float``). Core touchpoints: none.
"""
from __future__ import annotations

import csv
import dataclasses
import datetime as _dt
import enum
import hashlib
import json
import math
import os
import types
from pathlib import Path
from typing import Any, Iterable, Mapping


def to_jsonable(obj: Any, *, _depth: int = 0, max_depth: int = 60) -> Any:
    """Recursively convert ``obj`` into something ``json.dumps`` accepts.

    Handles the object types that occur in OsdagBridge results: ``MappingProxyType``
    (the frozen ``output_dict``), dataclasses, numpy scalars/arrays, tuples/sets,
    ``Path``, enums and non-finite floats (written as ``null`` with no silent
    substitution of a number). Objects that cannot be represented become their
    ``repr`` string, so nothing is dropped silently.
    """
    if _depth > max_depth:
        return f"<max depth {max_depth} reached: {type(obj).__name__}>"
    d = _depth + 1
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (Mapping, types.MappingProxyType)):
        return {str(k): to_jsonable(v, _depth=d) for k, v in obj.items()}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name), _depth=d) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple, set, frozenset)):
        seq = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        return [to_jsonable(v, _depth=d) for v in seq]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return to_jsonable(obj.value, _depth=d)
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()
    # numpy without importing it unconditionally
    tname = type(obj).__module__
    if tname.startswith("numpy"):
        try:
            if hasattr(obj, "tolist"):
                return to_jsonable(obj.tolist(), _depth=d)
            return to_jsonable(obj.item(), _depth=d)
        except Exception:  # pragma: no cover - defensive
            return repr(obj)
    if isinstance(obj, bytes):
        return f"<{len(obj)} bytes>"
    return repr(obj)


def dumps(obj: Any, *, indent: int | None = 2) -> str:
    """Serialise ``obj`` deterministically (sorted keys) after JSON-safe conversion."""
    return json.dumps(to_jsonable(obj), indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False)


def write_json(path: str | os.PathLike, obj: Any, *, indent: int | None = 2) -> Path:
    """Write ``obj`` as deterministic, JSON-safe UTF-8 JSON (parent folders created); returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(obj, indent=indent), encoding="utf-8")
    return path


def read_json(path: str | os.PathLike) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: str | os.PathLike, rows: Iterable[Mapping[str, Any]],
              columns: list[str] | None = None) -> Path:
    """Write a list of flat dicts as CSV. Column order: ``columns`` or first-seen order."""
    rows = [dict(r) for r in rows]
    if columns is None:
        columns = []
        for r in rows:
            for k in r:
                if k not in columns:
                    columns.append(k)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _csv_cell(r.get(k)) for k in columns})
    return path


def _csv_cell(v: Any) -> Any:
    """One CSV cell: ``None``/non-finite → empty, containers → compact JSON, other values unchanged."""
    if v is None:
        return ""
    if isinstance(v, float) and not math.isfinite(v):
        return ""
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(to_jsonable(v), sort_keys=True)
    return v


def stable_hash(obj: Any, length: int = 16) -> str:
    """SHA-256 of the canonical JSON form of ``obj`` (first ``length`` hex chars)."""
    digest = hashlib.sha256(dumps(obj, indent=None).encode("utf-8")).hexdigest()
    return digest[:length]


def file_sha256(path: str | os.PathLike, chunk: int = 1 << 16) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def utc_timestamp() -> str:
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def as_float(value: Any, default: float | None = None) -> float | None:
    """Parse numbers stored as numbers *or* strings (the GUI stores many as strings)."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else default
    try:
        text = str(value).strip()
        if text in ("", "NA", "None", "—", "-"):
            return default
        out = float(text)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default
