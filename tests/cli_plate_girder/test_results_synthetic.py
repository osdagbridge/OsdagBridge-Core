"""Result extraction, quantities, plots and reports on package objects produced with synthetic demands.

The demands are hand-made (see synthetic.py); the capacities, checks, deck design
and verdicts are computed by the real OsdagBridge code. These tests verify the
CLI's extraction/aggregation logic, not engineering results.
"""
import contextlib
import io
import json

import pytest

from osdagbridge_core.cli.plate_girder.config import load_config
from osdagbridge_core.cli.plate_girder.input_builder import build_input
from osdagbridge_core.cli.plate_girder.io_utils import stable_hash
from osdagbridge_core.cli.plate_girder.results import extract_results, flat_tables, summary_text


@pytest.fixture
def synthetic(custom_cfg):
    from synthetic import synthetic_run
    cfg = load_config(custom_cfg)
    built = build_input(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        run = synthetic_run(built.input_dict)
    res = extract_results(run, checks_cfg=cfg.data["checks"], built=built, config_meta={"project_name": "syn"})
    return cfg, built, run, res


def test_structure_and_json_safety(synthetic):
    _, _, _, res = synthetic
    for key in ("layout", "sections", "girder_checks", "framework_checks", "verdict", "quantities", "deck"):
        assert key in res
    json.dumps(res, allow_nan=False)
    assert set(res["sections"]) == {"G1", "G2", "G3", "G4"}


def test_every_package_check_is_reported_with_a_stage(synthetic):
    _, _, run, res = synthetic
    per_girder = run.bridge.output_dict["design_results"]["per_girder"]
    n_pkg = sum(len(g["checks"]) for g in per_girder.values())
    assert len(res["girder_checks"]) == n_pkg
    assert all(r["stage"] != "unclassified" for r in res["girder_checks"])
    ltb = [r for r in res["girder_checks"] if r["check_id"] == 5]
    assert ltb and all(r["stage"].startswith("construction") for r in ltb)


def test_package_verdict_is_passed_through(synthetic):
    _, _, run, res = synthetic
    out = run.bridge.output_dict
    assert res["verdict"]["package"]["girder"]["status"] == out["steeldesign.verdict"]["status"]
    assert res["verdict"]["package"]["deck"]["status"] == out["deckdesign.verdict"]["status"]


def test_slender_section_fails_framework_class_check(synthetic):
    _, _, _, res = synthetic
    cls_rows = [r for r in res["framework_checks"] if r["id"] == "FW-CLASS"]
    slender = [r for r in cls_rows if "Slender" in r["note"]]
    assert slender and all(r["status"] == "FAIL" for r in slender)
    assert res["verdict"]["extended_status"] == "FAIL"


def test_flags_never_count_as_fail(synthetic):
    _, _, _, res = synthetic
    lrf = [r for r in res["framework_checks"] if r["id"] == "FW-LRF"]
    assert lrf and lrf[0]["status"] == "ASSUMED"
    assert any("FW-LRF" in f for f in res["verdict"]["framework"]["flags"])


def test_girder_steel_quantity_by_hand(synthetic):
    _, _, _, res = synthetic
    a = (400 * 25 + 500 * 32 + (1600 - 25 - 32) * 12) * 1e-6        # m2
    expected = 4 * a * 30.0 * 7.85                                   # t (no double counting, 4 girders)
    girders = sum(l["mass_t"] for l in res["quantities"]["lines"] if l["item"].startswith("Girder "))
    assert girders == pytest.approx(expected, rel=1e-6)


def test_concrete_and_rebar_quantities(synthetic):
    _, built, _, res = synthetic
    d = built.input_dict
    conc = [l for l in res["quantities"]["lines"] if l["item"] == "Deck concrete"][0]
    assert conc["volume_m3"] == pytest.approx(d["typical_section.overall_bridge_width"] * 0.22 * 30.0, rel=1e-9)
    deck = res["deck"]["results"]
    bottom = [l for l in res["quantities"]["lines"] if "bottom transverse" in l["item"]][0]
    expect = float(deck["rebar_bottom_area"]) * 1e-6 * d["typical_section.overall_bridge_width"] * 30.0 * 7.85
    assert bottom["mass_t"] == pytest.approx(expect, rel=1e-6)


def test_extraction_is_deterministic(synthetic):
    cfg, built, run, res = synthetic
    again = extract_results(run, checks_cfg=cfg.data["checks"], built=built, config_meta={"project_name": "syn"})
    assert stable_hash(again) == stable_hash(res)


def test_tables_plots_and_html(synthetic, tmp_path):
    _, built, _, res = synthetic
    from osdagbridge_core.cli.plate_girder import plots, report
    tables = flat_tables(res)
    assert len(tables["girder_checks"]) == len(res["girder_checks"])
    made = plots.make_result_plots(res, tmp_path / "plots")
    assert not any(str(v).startswith("FAILED") for v in made.values())
    assert (tmp_path / "plots" / "utilization_by_check.png").stat().st_size > 1000
    html = report.html_report(res, made, tmp_path / "r.html", built_notes=built.notes)
    text = html.read_text(encoding="utf-8")
    assert "Framework checks" in text and "FW-LRF" in text
    assert "EXTENDED VERDICT" in summary_text(res)


def test_pdf_report_via_package_generator(synthetic, tmp_path):
    import shutil
    if not shutil.which("pdflatex"):
        pytest.skip("pdflatex not available")
    _, _, run, _ = synthetic
    from osdagbridge_core.cli.plate_girder import report
    res = report.pdf_report(run.bridge, {"name": "synthetic"}, tmp_path)
    assert res["tex"] and res["pdf"]
    state_note = report.save_state(run.bridge, tmp_path / "state.pkl")
    assert state_note is None
    again = report.pdf_report_from_state(tmp_path / "state.pkl", {"name": "synthetic"}, tmp_path / "again")
    assert again["pdf"]


def test_irc24_cl_504_7_minimum_sizes(synthetic):
    _, _, _, res = synthetic
    rows = res["framework_checks"]
    tmin = [r for r in rows if r["id"].startswith("FW-TMIN")]
    assert tmin and all(r["demand"] == 8.0 and "504.7.1(a)" in r["basis"] for r in tmin if r["status"] != "NOT_AVAILABLE")
    web = [r for r in tmin if r["id"] == "FW-TMIN-WEB"]
    assert all(r["status"] == "PASS" for r in web)            # 12 mm web >= 8 mm
    angles = [r for r in rows if r["id"] == "FW-ANGLE"]
    assert angles and all(r["status"] == "PASS" for r in angles)   # default IS 100 x 100 x 10


def test_cl_504_7_helpers():
    from osdagbridge_core.cli.plate_girder.framework_checks import _angle_legs, min_thickness
    assert min_thickness({}, "min_web_thickness_mm")[0] == 8.0
    assert min_thickness({"corrosion_protection": "one_side_inaccessible"}, "min_web_thickness_mm")[0] == 10.0
    assert min_thickness({"min_web_thickness_mm": 9}, "min_web_thickness_mm")[0] == 9.0
    assert _angle_legs("IS 100 x 100 x 10") == (100.0, 100.0)
    assert _angle_legs("ISA 60X40X6") == (60.0, 40.0)
