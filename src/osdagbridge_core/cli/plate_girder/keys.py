"""Search the package's input/output key constants (helps writing ``overrides:``).

Used by the ``keys`` terminal command (:mod:`.app`). Reads the ``KEY_*`` string constants that the
OsdagBridge core defines in ``osdagbridge_core.core.utils.common`` (read only; nothing in the core is changed).
"""
from __future__ import annotations

import re


def key_constants() -> dict[str, str]:
    """``{CONSTANT_NAME: "dotted.key.value"}`` from ``core/utils/common.py``."""
    from osdagbridge_core.core.utils import common
    return {n: v for n, v in vars(common).items() if n.startswith("KEY_") and isinstance(v, str)}


def search(pattern: str | None = None) -> list[tuple[str, str]]:
    """Return ``(CONSTANT_NAME, "dotted.key")`` pairs, sorted by key, optionally filtered.

    Args:
        pattern: case-insensitive regular expression matched against both the constant name and its dotted
            key; ``None`` or empty returns every key.

    Called by :func:`.app.cmd_keys`.
    """
    items = sorted(key_constants().items(), key=lambda kv: kv[1])
    if not pattern:
        return items
    rx = re.compile(pattern, re.IGNORECASE)
    return [(n, v) for n, v in items if rx.search(n) or rx.search(v)]
