"""Headless execution layer."""
import copy

import pytest
from conftest import full_stack_available


def test_run_design_does_not_mutate_input_and_classifies_errors(custom_cfg):
    from osdagbridge_core.cli.plate_girder.config import load_config
    from osdagbridge_core.cli.plate_girder.input_builder import build_input
    from osdagbridge_core.cli.plate_girder.session import run_design
    d = build_input(load_config(custom_cfg)).input_dict
    d["typical_section.no_of_girders"] = 1          # rejected by the package's own stage-1 validation
    before = copy.deepcopy(d)
    run = run_design(d)
    assert d == before
    assert run.status == "ERROR"
    assert run.error["stage"].startswith("1") and "Minimum 2 girders" in run.error["message"]
    assert run.stages and run.stages[-1].status == "error"


@pytest.mark.skipif(not full_stack_available(), reason="needs openseespy and osdag_core")
def test_real_design_repeatability(custom_cfg, tmp_path):
    """Integration: the same input twice gives identical extracted results (determinism)."""
    from osdagbridge_core.cli.plate_girder import api
    from osdagbridge_core.cli.plate_girder.io_utils import stable_hash
    a = api.run_all(custom_cfg, out_dir=tmp_path / "a", stop_after_results=True)
    b = api.run_all(custom_cfg, out_dir=tmp_path / "b", stop_after_results=True)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("run", "config")}   # noqa: E731
    assert stable_hash(strip(a.results)) == stable_hash(strip(b.results))
    assert a.exit_status in ("PASS", "FAIL", "INCOMPLETE")


def test_tee_supports_stream_api(tmp_path):
    """connect.py calls sys.stdout.reconfigure() on Windows; the log tee must accept it."""
    from osdagbridge_core.cli.plate_girder.session import _Tee
    with open(tmp_path / "l.log", "a", encoding="utf-8") as fh:
        t = _Tee(fh, None)
        t.reconfigure(encoding="utf-8", errors="ignore")
        assert t.fileno() == fh.fileno() and not t.isatty() and t.encoding == "utf-8"
        t.write("x\n")
    assert (tmp_path / "l.log").read_text() == "x\n"


def test_missing_osdag_core_fails_fast(custom_cfg, tmp_path, monkeypatch):
    from osdagbridge_core.cli.plate_girder import api
    from osdagbridge_core.cli.plate_girder.errors import EnvironmentProblem
    monkeypatch.setattr(api, "osdag_core_available", lambda: False)
    with pytest.raises(EnvironmentProblem):
        api.run_all(custom_cfg, out_dir=tmp_path, stop_after_results=True)
