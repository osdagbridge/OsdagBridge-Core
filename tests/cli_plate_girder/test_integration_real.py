"""End-to-end runs on the real analysis stack (skipped unless openseespy and osdag_core are installed)."""
import pytest
import yaml
from conftest import full_stack_available

pytestmark = pytest.mark.skipif(not full_stack_available(), reason="needs openseespy and osdag_core")


def test_all_command_produces_every_output(template_path, tmp_path):
    from osdagbridge_core.cli.plate_girder.app import main
    from osdagbridge_core.cli.plate_girder.errors import ExitCode
    cfg = yaml.safe_load(template_path.read_text())
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    code = main(["all", str(p), "-o", str(out), "--no-pdf"])
    assert code in (ExitCode.OK, ExitCode.DESIGN_FAILED)
    for f in ("results.json", "summary.txt", "input_dict.json", "run.log", "manifest.json",
              "csv/girder_checks.csv", "plots/utilization_by_check.png", "report/design_summary.html"):
        assert (out / f).exists(), f


def test_results_match_live_bridge(custom_cfg, tmp_path):
    from osdagbridge_core.cli.plate_girder import api
    wf = api.run_all(custom_cfg, out_dir=tmp_path, stop_after_results=True)
    dr = wf.run.bridge.output_dict["design_results"]
    assert wf.results["layout"]["span_m"] == dr["span_m"]
    n = sum(len(g["checks"]) for g in dr["per_girder"].values())
    assert len(wf.results["girder_checks"]) == n
    # the CLI never changes a package verdict
    assert wf.results["verdict"]["package"]["girder"]["status"] == wf.run.bridge.output_dict["steeldesign.verdict"]["status"]


def test_candidate_variables_reach_the_designer(custom_cfg, tmp_path):
    """Plate dimensions given in the configuration are the ones the designer checked."""
    from osdagbridge_core.cli.plate_girder import api
    custom_cfg["design"]["girder"]["web_thickness_mm"] = 14
    wf = api.run_all(custom_cfg, out_dir=tmp_path, stop_after_results=True)
    for s in wf.results["sections"].values():
        assert s["tw_mm"] == 14 and s["D_mm"] == 1600
