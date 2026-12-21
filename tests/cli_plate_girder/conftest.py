"""Shared fixtures for the plate-girder CLI tests.

Run from the repository root:   python -m pytest tests/cli_plate_girder -v
Integration tests that need the real analysis stack (openseespy, opensees_analyzer,
osdag_core) are skipped automatically when it is unavailable.
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "src") not in sys.path:          # works without "pip install -e ."
    sys.path.insert(0, str(REPO / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLBACKEND", "Agg")

LOCATION = {"method": "custom_data", "wind_speed_mps": 44, "seismic_zone": "III", "max_temp_c": 45, "min_temp_c": 5}
DIMS = {"total_depth_mm": 1600, "top_flange_width_mm": 400, "top_flange_thickness_mm": 25,
        "bottom_flange_width_mm": 500, "bottom_flange_thickness_mm": 32, "web_thickness_mm": 12}


def real_analysis_available() -> bool:
    """True only when the genuine OpenSees stack is importable and callable."""
    try:
        import openseespy.opensees as ops
        ops.wipe()
        return True
    except Exception:
        return False


def osdag_core_available() -> bool:
    try:
        import osdag_core  # noqa: F401
        return True
    except Exception:
        return False


def full_stack_available() -> bool:
    """True when a complete design can run: OpenSees and osdag_core both importable."""
    return real_analysis_available() and osdag_core_available()


@pytest.fixture
def basic_cfg() -> dict:
    return {"project": {"name": "pytest bridge"},
            "bridge": {"span_m": 30.0, "carriageway_width_m": 7.5},
            "materials": {"girder": "E 350A", "deck_concrete": "M40"},
            "location": copy.deepcopy(LOCATION)}


@pytest.fixture
def custom_cfg(basic_cfg) -> dict:
    cfg = copy.deepcopy(basic_cfg)
    cfg["layout"] = {"n_girders": 4, "deck_thickness_mm": 220, "n_cross_bracings": 5}
    cfg["design"] = {"mode": "Custom", "girder": dict(DIMS),
                     "stiffeners": {"intermediate": True, "intermediate_spacing_mm": 1250,
                                    "intermediate_thickness_mm": 12, "bearing_thickness_mm": 20}}
    return cfg


@pytest.fixture
def template_path(tmp_path) -> Path:
    from osdagbridge_core.cli.plate_girder.templates import FULL_TEMPLATE
    p = tmp_path / "bridge.yaml"
    p.write_text(FULL_TEMPLATE, encoding="utf-8")
    return p
