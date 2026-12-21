"""Input model and Stage-I screening (no OpenSees needed).

Run from the repository root:   python -m pytest tests/optimizer -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from osdagbridge_core.cli.plate_girder.config import load_config          # noqa: E402
from osdagbridge_core.cli.plate_girder.input_builder import build_input    # noqa: E402
from osdagbridge_core.cli.plate_girder.model import DesignCase, GirderSection, Site, Superstructure  # noqa: E402
from osdagbridge_core.optimizer import Stage1, Stage1Bounds, UnitCosts, size_girder, SizingRules    # noqa: E402
from osdagbridge_core.optimizer.loads import lever_shares                 # noqa: E402
from osdagbridge_core.optimizer.sizing import class_limits                 # noqa: E402

EXAMPLE = REPO / "examples" / "plate_girder" / "cli" / "bridge_custom.yaml"
COSTS = UnitCosts(steel_per_t=1.0, rebar_per_t=1.0, concrete_per_m3=1.0)


@pytest.fixture(scope="module")
def base():
    return DesignCase.from_config(EXAMPLE)


# ---- input model -------------------------------------------------------------------

def test_model_builds_the_same_input_as_the_yaml(base):
    assert base.build().input_dict == build_input(load_config(EXAMPLE)).input_dict


def test_model_round_trip_and_derived_layout(base):
    assert DesignCase.from_config(base.to_config()) == base
    inp = base.with_(n_girders=5).build().input_dict
    assert inp["typical_section.no_of_girders"] == 5
    assert inp["typical_section.girder_spacing"] == pytest.approx(8.4 / 5)


def test_model_rejects_dependent_or_inconsistent_inputs():
    with pytest.raises(ValueError):
        Superstructure(30, 7.5, 1, 220)
    with pytest.raises(ValueError):
        GirderSection(100, 300, 60, 300, 60, 10)
    with pytest.raises(ValueError):
        Site(wind_speed_mps=44)
    with pytest.raises(ValueError, match="derived"):
        cfg = load_config(EXAMPLE).data
        cfg["layout"]["girder_spacing_m"] = 2.0
        DesignCase.from_config(cfg)


# ---- Stage I -------------------------------------------------------------------

def test_lever_shares_are_statically_admissible():
    g = np.array([1.05, 3.15, 5.25, 7.35])
    z = np.linspace(0.0, 8.4, 50)
    sh = lever_shares(g, z)
    assert np.allclose(sh.sum(axis=0), 1.0)                       # vertical equilibrium
    assert np.allclose((sh * g[:, None]).sum(axis=0), z)            # moment equilibrium


def test_sizing_respects_class_depth_and_minimum_plates():
    rules = SizingRules()
    s = size_girder(7000.0, 900.0, fy=350.0, span_m=30.0, deck_thickness_mm=220.0, rules=rules)
    g = s.section
    web_lim, fl_lim = class_limits(350.0)
    assert g.web_depth_mm / g.web_thickness_mm <= web_lim["Semi-Compact"]
    assert (g.top_flange_width_mm - g.web_thickness_mm) / 2 / g.top_flange_thickness_mm <= fl_lim["Semi-Compact"]
    assert g.total_depth_mm >= 30000 / 30 and g.total_depth_mm + 220 >= 30000 / 25
    assert g.web_thickness_mm >= 8 and s.u_M <= 1.0 and s.u_V <= 1.0


def test_stage1_candidate_and_handoff(base):
    st = Stage1(base, COSTS, Stage1Bounds(n_girders=(4, 4), deck_thickness_mm=(240, 240)))
    run = st.run()
    r = run.results[0]
    assert r.status == "FEASIBLE", r.reason
    assert r.girder_spacing_m == pytest.approx(2.1)
    assert r.cost == pytest.approx(r.steel_t + r.rebar_t + r.concrete_m3)
    case = run.top(1)[0]
    assert case.superstructure.girder == r.section and case.build().mode == "Custom"


def test_stage1_reports_invalid_candidates(base):
    r = Stage1(base, COSTS).evaluate(4, 100.0)        # stud height no longer fits the slab
    assert r.status == "INVALID" and "stud" in r.reason.lower()
