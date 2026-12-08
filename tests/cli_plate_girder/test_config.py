"""Configuration loading and structural validation."""
import pytest
import yaml

from osdagbridge_core.cli.plate_girder.config import load_config
from osdagbridge_core.cli.plate_girder.errors import ConfigError
from osdagbridge_core.cli.plate_girder.templates import FULL_TEMPLATE, MINIMAL_TEMPLATE


def test_templates_are_valid():
    for text in (FULL_TEMPLATE, MINIMAL_TEMPLATE):
        cfg = load_config(yaml.safe_load(text))
        assert cfg.data["bridge"]["span_m"] == 30.0


def test_defaults_filled(basic_cfg):
    cfg = load_config(basic_cfg)
    assert cfg.data["bridge"]["skew_angle_deg"] == 0.0
    assert cfg.data["checks"]["max_section_class"] == 3
    assert cfg.data["analysis"]["allow_default_environment"] is False


def test_unknown_key_with_suggestion(basic_cfg):
    basic_cfg["bridge"]["spn_m"] = 25
    with pytest.raises(ConfigError) as ei:
        load_config(basic_cfg)
    assert any("did you mean 'bridge.span_m'" in d for d in ei.value.details)


def test_type_range_and_choice_errors_are_all_reported(basic_cfg):
    basic_cfg["bridge"]["span_m"] = "thirty"
    basic_cfg["layout"] = {"deck_thickness_mm": 50}
    basic_cfg["bridge"]["footpath"] = "Left"
    with pytest.raises(ConfigError) as ei:
        load_config(basic_cfg)
    text = "\n".join(ei.value.details)
    assert "bridge.span_m" in text and "deck_thickness_mm" in text and "footpath" in text


def test_missing_required(basic_cfg):
    del basic_cfg["bridge"]["span_m"]
    with pytest.raises(ConfigError):
        load_config(basic_cfg)


def test_file_loading_yaml_and_json(tmp_path, basic_cfg):
    import json
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(basic_cfg))
    (tmp_path / "a.json").write_text(json.dumps(basic_cfg))
    assert load_config(tmp_path / "a.yaml").data == load_config(tmp_path / "a.json").data


def test_osi_file_is_taken_as_base_input(tmp_path):
    (tmp_path / "g.osi").write_text(yaml.dump({"geometry.span": 30.0, "geometry.carriageway_width": 7.5}))
    cfg = load_config(tmp_path / "g.osi")
    assert cfg.kind == "osi" and cfg.base_input["geometry.span"] == 30.0
