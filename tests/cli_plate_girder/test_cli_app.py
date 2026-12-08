"""Terminal front end (commands that do not need the analysis stack)."""
import json

import yaml

from osdagbridge_core.cli.plate_girder.app import main
from osdagbridge_core.cli.plate_girder.errors import ExitCode


def test_validate_ok(template_path, capsys):
    assert main(["validate", str(template_path)]) == ExitCode.OK
    assert "Configuration valid" in capsys.readouterr().out


def test_validate_writes_input(template_path, tmp_path):
    out = tmp_path / "input.json"
    assert main(["validate", str(template_path), "--write-input", str(out)]) == ExitCode.OK
    assert json.loads(out.read_text())["geometry.span"] == 30.0


def test_invalid_config_exit_code(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"bridge": {"span_m": 30, "carriageway_widht_m": 7.5}}))
    assert main(["validate", str(bad)]) == ExitCode.INVALID_INPUT
    assert "did you mean" in capsys.readouterr().err


def test_engineering_invalid_exit_code(tmp_path):
    cfg = {"bridge": {"span_m": 80, "carriageway_width_m": 7.5}, "analysis": {"allow_default_environment": True}}
    p = tmp_path / "span.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert main(["validate", str(p)]) == ExitCode.INVALID_INPUT


def test_missing_file_exit_code(tmp_path):
    assert main(["validate", str(tmp_path / "nope.yaml")]) == ExitCode.INVALID_INPUT


def test_template_and_keys(tmp_path, capsys):
    out = tmp_path / "t.yaml"
    assert main(["template", "-o", str(out)]) == ExitCode.OK and out.exists()
    assert main(["keys", "shear_studs"]) == ExitCode.OK
    assert "design_options.shear_studs.diameter" in capsys.readouterr().out
    assert main(["keys", "--schema"]) == ExitCode.OK
