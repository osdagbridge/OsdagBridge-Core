"""PSO Stage II with synthetic analyses (no OpenSees needed).

Run from the repository root:   python -m pytest tests/optimizer -v
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "tests" / "cli_plate_girder"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synthetic import DEFAULT_DEMAND, synthetic_run                                     # noqa: E402
from osdagbridge_core.cli.plate_girder.model import DesignCase                                 # noqa: E402
from osdagbridge_core.cli.plate_girder.results import extract_results                          # noqa: E402
from osdagbridge_core.core.bridge_types.plate_girder.designer import DemandEnvelope           # noqa: E402
from osdagbridge_core.optimizer import PSO, PSOSettings, Stage1, Stage1Bounds, UnitCosts  # noqa: E402
from osdagbridge_core.optimizer import pso as P                                                # noqa: E402
from osdagbridge_core.optimizer.analysis import Analysis                                       # noqa: E402
from osdagbridge_core.optimizer.plots import pso_plots                                         # noqa: E402

EXAMPLE = REPO / "examples" / "plate_girder" / "cli" / "bridge_custom.yaml"
COSTS = UnitCosts(steel_per_t=90_000, rebar_per_t=75_000, concrete_per_m3=8_000)


def _fake_analysis(inp: dict, checks: dict) -> Analysis:
    with contextlib.redirect_stdout(io.StringIO()):
        res = extract_results(synthetic_run(inp), checks_cfg=checks)
    n = len(res["sections"])
    nsc = int(float(inp.get("design_options_cont.fatigue.load_cycles", 2000000)))
    dem = {f"G{i + 1}": DemandEnvelope(**DEFAULT_DEMAND, Nsc=nsc, member=f"G{i + 1}", source="synthetic")
           for i in range(n)}
    return Analysis("COMPLETED", 0.0, res, dem)


@pytest.fixture(scope="module")
def stage1_run():
    base = DesignCase.from_config(EXAMPLE)
    return Stage1(base, COSTS, Stage1Bounds(n_girders=(3, 4), deck_thickness_mm=(220, 240))).run()


@pytest.fixture
def fake_analyses(monkeypatch):
    calls = []

    def fake_many(inputs, checks, workers=1):
        calls.append(len(inputs))
        return [_fake_analysis(i, checks) for i in inputs]
    monkeypatch.setattr(P, "analyse_many", fake_many)
    return calls


def test_pso_finds_a_verified_optimum(stage1_run, fake_analyses, tmp_path):
    cfg = PSOSettings(candidates=2, particles=6, iterations=12, final_window=3, tol=0.0, seed=2)
    run = PSO(COSTS, settings=cfg).run(stage1_run, progress=False)

    planned = {0, 4, 9, 10, 11, 12}                            # 0, 30 %, 90 %, 100 % + last 3 iterations
    assert set(run.analysis_iterations) <= planned and run.analysis_iterations[0] == 0
    assert len(fake_analyses) == len(run.analysis_iterations)   # unchanged bests are not re-analysed
    assert run.stop_reason == "max_iterations" and run.iterations_run == 12
    assert run.optimum is not None and run.optimum.passed
    assert run.optimum.cost == min(d.cost for d in run.analysed if d.passed)
    first = [d for d in run.analysed[:2]]                      # the two Stage-I sections
    assert run.optimum.steel_t <= min(d.steel_t for d in first)
    out = run.save(tmp_path)
    assert {p.name for p in out.iterdir()} == {"analyses", "analyses.csv", "optimum.yaml", "pso_history.csv",
                                               "pso_particles.csv", "pso_trajectories.csv", "run.json", "run.pkl"}
    assert len(list((out / "analyses").iterdir())) == len(run.analysed)
    again = P.PSORun.load(out)
    assert again.optimum.cost == run.optimum.cost and len(again.trajectories) == len(run.trajectories)
    assert {r["particle"] for r in run.trajectories} == set(range(cfg.particles))
    assert len(pso_plots(run, tmp_path / "plots", dcr_limit=cfg.dcr_limit)) == 6


def test_cross_frames_are_a_variable_and_priced(stage1_run, fake_analyses):
    cfg = PSOSettings(particles=6, iterations=6, final_window=1, seed=3)
    pick = stage1_run.ranked[1]
    run = PSO(COSTS, settings=cfg).run(stage1_run, [pick], progress=False)
    assert {r["candidate"] for r in run.history} == {f"n={pick.n_girders} d={pick.deck_thickness_mm:g}"}
    assert len({r["n_cross_bracings"] for r in run.particles}) > 1
    assert all("bearing_thickness_mm" not in k for k in run.particles[0])
    d = run.optimum
    assert 2 <= d.case.superstructure.n_cross_bracings <= 9
    s = d.case.superstructure                       # cross-frames sit on intermediate stiffeners
    bay = s.span_m * 1000 / (s.n_cross_bracings + 1)
    k = round(bay / s.stiffeners.intermediate_spacing_mm)
    assert abs(k * s.stiffeners.intermediate_spacing_mm - bay) <= 0.1 * k + 1e-6
    # IS 100x100x10 double angles: A = 2 (100 + 100 - 10) 10 = 3800 mm2 per member
    s = d.case.build().input_dict["typical_section.girder_spacing"] * 1000
    D = d.case.superstructure.girder.total_depth_mm
    per_frame = 3800 * (2 * s + 2 * (s * s + D * D) ** 0.5) * 7.85e-9
    assert d.bracing_t == pytest.approx(per_frame * d.case.superstructure.n_cross_bracings * (pick.n_girders - 1))


def test_stops_when_the_best_cost_stalls(stage1_run, fake_analyses):
    cfg = PSOSettings(candidates=1, particles=5, iterations=40, final_window=2, tol=0.5, patience=2, seed=4)
    run = PSO(COSTS, settings=cfg).run(stage1_run, progress=False)
    assert run.stop_reason == "objective" and run.iterations_run < 40
    assert run.analysis_iterations[-1] == run.iterations_run or run.optimum is not None


def test_designed_bracing_is_counted_once(stage1_run, monkeypatch):
    """With bracing quantities in the take-off (designed members), the estimate is not added on top."""
    def fake_many(inputs, checks, workers=1):
        out = [_fake_analysis(i, checks) for i in inputs]
        for a in out:
            q = a.results["quantities"]
            q["lines"].append({"item": "Cross-bracing diagonals", "category": "structural_steel", "quantity": 8,
                               "unit": "no.", "volume_m3": None, "mass_t": 1.5, "basis": "", "status": "OK",
                               "note": ""})
            q["totals"]["structural_steel_t"] = (q["totals"]["structural_steel_t"] or 0.0) + 1.5
        return out
    monkeypatch.setattr(P, "analyse_many", fake_many)
    cfg = PSOSettings(candidates=1, particles=5, iterations=4, final_window=1, seed=6)
    run = PSO(COSTS, settings=cfg).run(stage1_run, progress=False)
    for d in run.analysed:
        assert d.bracing_t == pytest.approx(1.5)
        total = d.results["quantities"]["totals"]
        assert d.steel_t + d.bracing_t == pytest.approx(total["structural_steel_t"] + (total["shear_connectors_t"] or 0))


def test_top_per_n(stage1_run):
    groups = stage1_run.top_per_n(2)
    assert all(len(rs) <= 2 for rs in groups.values())
    assert all(rs == sorted(rs, key=lambda r: r.cost) for rs in groups.values())
    assert sorted(groups) == sorted({r.n_girders for r in stage1_run.ranked})


def test_pso_is_repeatable(stage1_run, fake_analyses):
    cfg = PSOSettings(candidates=1, particles=5, iterations=6, final_window=1, seed=7)
    a = PSO(COSTS, settings=cfg).run(stage1_run, progress=False)
    b = PSO(COSTS, settings=cfg).run(stage1_run, progress=False)
    assert a.optimum.case.superstructure == b.optimum.case.superstructure


def test_repair_when_no_analysed_design_passes(stage1_run, monkeypatch, tmp_path):
    """Every swarm analysis fails (DCRs 30 % above the frozen prediction): the closest design is repaired."""
    state = {"repair": False}

    def fake_many(inputs, checks, workers=1):
        out = [_fake_analysis(i, checks) for i in inputs]
        if not state["repair"]:
            for a in out:
                a.results["verdict"]["extended_status"] = "FAIL"
                for c in a.results["girder_checks"]:
                    if c.get("dcr") is not None:
                        c["dcr"] *= 1.30
        return out
    monkeypatch.setattr(P, "analyse_many", fake_many)
    original = P.PSO._repair

    def repair(self, *args, **kwargs):
        state["repair"] = True
        return original(self, *args, **kwargs)
    monkeypatch.setattr(P.PSO, "_repair", repair)
    cfg = PSOSettings(candidates=1, particles=5, iterations=4, final_window=1, seed=5)
    run = PSO(COSTS, settings=cfg).run(stage1_run, progress=False)
    assert run.status == "repaired" and run.optimum is not None and run.optimum.origin == "repair"
    assert run.optimum.passed and not run.unresolved
    first = [d for d in run.analysed if d.origin == "pso"]
    assert run.optimum.steel_t >= min(d.steel_t for d in first)
    # the plots place the repair analyses after the scheduled rounds
    with contextlib.redirect_stdout(io.StringIO()):
        pso_plots(run, tmp_path / "plots", dcr_limit=cfg.dcr_limit)
    assert (tmp_path / "plots" / "pso_analyses.png").exists()


def test_no_repair_when_a_design_passes(stage1_run, fake_analyses):
    cfg = PSOSettings(candidates=1, particles=5, iterations=4, final_window=1, seed=5)
    run = PSO(COSTS, settings=cfg).run(stage1_run, progress=False)
    assert run.status == "optimised" and all(d.origin == "pso" for d in run.analysed)
