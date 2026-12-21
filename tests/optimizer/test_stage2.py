"""Stage-II building blocks with synthetic analyses (no OpenSees needed).

The OpenSees analysis is replaced by the CLI tests' synthetic harness: the real
package girder/deck checks run on hand-made demand envelopes. This exercises the
frozen-demand checker and the design-variable grid used by the PSO.

Run from the repository root:   python -m pytest tests/optimizer -v
"""
from __future__ import annotations

import contextlib
import io
import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "tests" / "cli_plate_girder"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synthetic import DEFAULT_DEMAND, synthetic_run                                     # noqa: E402
from osdagbridge_core.cli.plate_girder.model import DesignCase, GirderSection                  # noqa: E402
from osdagbridge_core.cli.plate_girder.results import extract_results                          # noqa: E402
from osdagbridge_core.core.bridge_types.plate_girder.designer import DemandEnvelope           # noqa: E402
from osdagbridge_core.optimizer import Stage1, Stage2Variables                                 # noqa: E402
from osdagbridge_core.optimizer import stage2 as S2
from osdagbridge_core.optimizer.geometry import min_stiffener_thickness_mm                                            # noqa: E402
from osdagbridge_core.optimizer.analysis import Analysis                                       # noqa: E402

EXAMPLE = REPO / "examples" / "plate_girder" / "cli" / "bridge_custom.yaml"


def _fake_analysis(inp: dict, checks: dict) -> Analysis:
    with contextlib.redirect_stdout(io.StringIO()):
        res = extract_results(synthetic_run(inp), checks_cfg=checks)
    n = len(res["sections"])
    nsc = int(float(inp.get("design_options_cont.fatigue.load_cycles", 2000000)))
    dem = {f"G{i + 1}": DemandEnvelope(**{k: v * (1.0 if i in (0, n - 1) else 0.92) for k, v in DEFAULT_DEMAND.items()},
                                       Nsc=nsc, member=f"G{i + 1}", source="synthetic") for i in range(n)}
    return Analysis("COMPLETED", 0.0, res, dem)


@pytest.fixture(scope="module")
def case():
    return DesignCase.from_config(EXAMPLE).with_(girder=GirderSection(1400, 550, 25, 550, 25, 14))


def test_frozen_checker_reproduces_the_full_run(case):
    a = _fake_analysis(case.build().input_dict, case.extra["checks"])
    chk = S2.FrozenDemandChecker(case, a, limit=0.97, rules=Stage1._rules_from_case(case), max_class=3)
    t = chk.evaluate(case)
    for c in a.results["girder_checks"]:
        if c["check_id"] != 5:
            assert t.ratios[f"{c['girder']} {c['check_id']} {c['name']}"] == pytest.approx(c["dcr"] or 0.0)


def test_geometric_screen_runs_no_check(case):
    a = _fake_analysis(case.build().input_dict, case.extra["checks"])
    chk = S2.FrozenDemandChecker(case, a, limit=0.97, rules=Stage1._rules_from_case(case), max_class=3)
    slender = case.with_(girder=GirderSection(2000, 550, 25, 550, 25, 8))      # d/t_w = 244
    t = chk.evaluate(slender)
    assert not t.feasible and t.steel_t is None and t.ratios["girder: web class"] > 1


def test_stiffener_spacing_follows_cross_frames(case):
    """k panels per cross-frame bay: c = L/((N+1)·k), so every cross-frame sits on a stiffener."""
    space = S2._Space(Stage2Variables(stiffener_spacing_mm=(1000, 3000), cross_bracings=(2, 9)), case)
    assert "stiffeners.panels_per_bay" in space.names
    span_mm = case.superstructure.span_m * 1000
    for x in (space.index_of(case), tuple(len(g) - 1 for g in space.grids), tuple(0 for _ in space.grids)):
        s = space.case(x).superstructure
        bay = span_mm / (s.n_cross_bracings + 1)
        k = round(bay / s.stiffeners.intermediate_spacing_mm)
        assert k >= 1 and abs(k * s.stiffeners.intermediate_spacing_mm - bay) <= 0.1 * k + 1e-6
    # the start keeps the case's stiffeners, but no thinner than the outstand rule needs (20·t·ε)
    start, given = space.case(space.index_of(case)).superstructure.stiffeners, case.superstructure.stiffeners
    need = min_stiffener_thickness_mm(case.superstructure.girder, space.fy)
    assert start.intermediate_thickness_mm >= max(given.intermediate_thickness_mm, need) - 1e-9
    assert (start.intermediate_spacing_mm, start.bearing_thickness_mm) == \
        (given.intermediate_spacing_mm, given.bearing_thickness_mm)


def test_stiffener_spacing_bounds_are_geometric_rules(case):
    a = _fake_analysis(case.build().input_dict, case.extra["checks"])
    chk = S2.FrozenDemandChecker(case, a, limit=0.97, rules=Stage1._rules_from_case(case), max_class=3,
                                 stiffener_spacing_mm=(1000, 3000))
    wide = case.with_(n_cross_bracings=2, stiffeners=replace(case.superstructure.stiffeners,
                                                             intermediate_spacing_mm=5000))   # 15 m / 3
    t = chk.evaluate(wide)
    assert not t.feasible and t.steel_t is None and t.ratios["girder: stiffener spacing <= max"] > 1


def test_bracing_ratios_from_framework_checks():
    """Cross-bracing rows become 'brace:' ratios; a member without a section counts as failing; end diaphragms
    and rows without a ratio are ignored."""
    results = {"framework_checks": [
        {"id": "FW-BRACE", "name": "Cross-bracing G1-G2 / chord / compression", "status": "WARN", "dcr": 0.95},
        {"id": "FW-BRACE", "name": "Cross-bracing G2-G3 / chord / compression", "status": "FAIL", "dcr": None},
        {"id": "FW-BRACE", "name": "End diaphragm G1-G2 / chord / compression", "status": "FAIL", "dcr": 1.2},
        {"id": "FW-BRACE", "name": "Cross-bracing G3-G4 / diagonal / tension", "status": "NOT_AVAILABLE"},
        {"id": "FW-CLASS", "name": "Cross-bracing look-alike", "status": "PASS", "dcr": 0.5},
    ]}
    r = S2._bracing_ratios(results)
    assert r == {"brace: Cross-bracing G1-G2 / chord / compression": 0.95,
                 "brace: Cross-bracing G2-G3 / chord / compression": S2.BRACE_NO_SECTION_RATIO}
    assert S2._bracing_ratios(None) == {}


def test_thickness_lists_give_exactly_those_values(case):
    """A list of thicknesses is the grid itself (sorted, no duplicates); a tuple stays a SAIL range."""
    v = Stage2Variables(flange_thickness_mm=[25, 16, 20, 20], web_thickness_mm=[12, 10],
                        stiffener_thickness_mm={12, 10}, bearing_thickness_mm=[32, 20, 25])
    assert v.flange_thickness_mm == [16.0, 20.0, 25.0] and v.stiffener_thickness_mm == [10.0, 12.0]
    space = S2._Space(v, case)
    grid = dict(zip(space.names, space.grids))
    assert grid["girder.top_flange_thickness_mm"] == grid["girder.bottom_flange_thickness_mm"] == [16.0, 20.0, 25.0]
    assert grid["girder.web_thickness_mm"] == [10.0, 12.0]
    assert grid["stiffeners.intermediate_thickness_mm"] == [10.0, 12.0]
    assert grid["stiffeners.bearing_thickness_mm"] == [20.0, 25.0, 32.0]
    for x in (space.index_of(case), tuple(len(g) - 1 for g in space.grids), tuple(0 for _ in space.grids)):
        s = space.case(x).superstructure
        g = s.girder
        assert {g.top_flange_thickness_mm, g.bottom_flange_thickness_mm} <= {16.0, 20.0, 25.0}
        assert g.web_thickness_mm in (10.0, 12.0)
        assert s.stiffeners.intermediate_thickness_mm in (10.0, 12.0)
        assert s.stiffeners.bearing_thickness_mm in (20.0, 25.0, 32.0)
    ranged = S2._Space(Stage2Variables(web_thickness_mm=(10, 16)), case)
    assert dict(zip(ranged.names, ranged.grids))["girder.web_thickness_mm"] == \
        [t for t in S2.PLATES_MM if 10 <= t <= 16]


@pytest.mark.parametrize("spec", [(10, 12, 16), [], [0, 10], (30, 20), ["a"]])
def test_thickness_input_errors(spec):
    with pytest.raises(ValueError):
        Stage2Variables(web_thickness_mm=spec)


def test_symmetric_flanges_share_one_width_and_thickness(case):
    """With symmetric_flanges the top and bottom flanges are one width and one thickness variable."""
    space = S2._Space(Stage2Variables(symmetric_flanges=True, flange_thickness_mm=[16, 20, 25]), case)
    assert [n for n in space.names if n.startswith("girder.")] == \
        ["girder.total_depth_mm", "girder.flange_width_mm", "girder.flange_thickness_mm", "girder.web_thickness_mm"]
    assert len(space.names) == len(S2._Space(Stage2Variables(flange_thickness_mm=[16, 20, 25]), case).names) - 2
    for x in (space.index_of(case), tuple(len(g) - 1 for g in space.grids), tuple(0 for _ in space.grids)):
        g = space.case(x).superstructure.girder
        assert g.top_flange_width_mm == g.bottom_flange_width_mm
        assert g.top_flange_thickness_mm == g.bottom_flange_thickness_mm in (16.0, 20.0, 25.0)
        vals = space.values(x)
        assert vals["girder.top_flange_width_mm"] == vals["girder.bottom_flange_width_mm"]
    # the start point covers the larger flange of the case
    s = case.superstructure.girder
    g0 = space.case(space.index_of(case)).superstructure.girder
    assert g0.top_flange_width_mm >= max(s.top_flange_width_mm, s.bottom_flange_width_mm) - 1e-9
