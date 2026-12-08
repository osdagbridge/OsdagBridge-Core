"""Translation of a configuration into a GUI-equivalent, internally consistent input dictionary."""
import contextlib
import copy
import io
import math

import pytest

from osdagbridge_core.cli.plate_girder.config import load_config
from osdagbridge_core.cli.plate_girder.errors import InputValidationError
from osdagbridge_core.cli.plate_girder.input_builder import build_input
from osdagbridge_core.cli.plate_girder.section_sync import (
    GirderDims, align_stiffeners_with_cross_frames, aligned_stiffener_spacing, girder_dims, section_properties,
)
from osdagbridge_core.core.utils.common import (
    KEY_MP_GIRDER_SECTIONAL_AREA, KEY_MP_GIRDER_SECTIONAL_IZ, KEY_MP_STIFFENER_INTERMEDIATE_SPACING,
    KEY_TS_DECK_OVERHANG, KEY_TS_DECK_THICKNESS, KEY_TS_GIRDER_SPACING, KEY_TS_NO_OF_GIRDERS, KEY_TS_OVERALL_WIDTH,
)


def build(cfg):
    return build_input(load_config(cfg))


def test_default_build_equals_gui_sequence(basic_cfg):
    """No layout/design options: identical to BASIC_INPUT_DICT + material priming + solve_extend (GUI path)."""
    from osdagbridge_core.core.bridge_types.plate_girder.defaults import BASIC_INPUT_DICT, solve_extend_basic_input_dict
    from osdagbridge_core.cli.plate_girder import materials
    basic_cfg["bridge"].update({"skew_angle_deg": 5.0, "footpath": "Both Sides"})
    built = build(basic_cfg)
    gui = copy.deepcopy(BASIC_INPUT_DICT)
    gui.update({"geometry.span": 30.0, "geometry.carriageway_width": 7.5, "geometry.skew_angle": 5.0,
                "geometry.footpath": "Both Sides", "material.girder": "E 350A", "material.deck": "M40"})
    materials.prime_material_inputs(gui)
    with contextlib.redirect_stdout(io.StringIO()):
        solve_extend_basic_input_dict(gui)
    gui["project.location"] = built.input_dict["project.location"]
    align_stiffeners_with_cross_frames(gui)          # the one deliberate addition to the GUI sequence
    diff = sorted(k for k in set(gui) | set(built.input_dict) if gui.get(k) != built.input_dict.get(k))
    assert diff == []


def test_stiffener_spacing_is_reduced_to_divide_the_cross_frame_spacing(custom_cfg):
    """L = 30 m, N = 5: cross-frames every 5000 mm; c = 1500 is reduced to 1250 (4 panels per bay)."""
    custom_cfg["design"]["stiffeners"]["intermediate_spacing_mm"] = 1500
    built = build(custom_cfg)
    d = built.input_dict
    n = int(d[KEY_TS_NO_OF_GIRDERS])
    values = {float(d[KEY_MP_STIFFENER_INTERMEDIATE_SPACING + f".G{i + 1}.M1"]) for i in range(n)}
    assert values == {1250.0}
    assert any("1500 mm -> 1250 mm" in w for w in built.warnings)


def test_aligned_stiffener_spacing_is_kept(custom_cfg):
    built = build(custom_cfg)                        # 1250 mm already divides 5000 mm
    assert not any("intermediate stiffener spacing" in w for w in built.warnings)


@pytest.mark.parametrize("bay, c, expected", [(5000, 1500, (4, 1250.0)), (5000, 1250, (4, 1250)),
                                               (3000, 1500, (2, 1500)), (2857.14, 1500, (2, 1428.5)),
                                               (2000, 2500, (1, 2000.0))])
def test_aligned_stiffener_spacing(bay, c, expected):
    k, c_new = aligned_stiffener_spacing(bay, c)
    assert (k, c_new) == expected and c_new <= c and k * c_new <= bay + 1e-9


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_girder_count_propagates_to_layout_and_dynamic_keys(basic_cfg, n):
    basic_cfg["layout"] = {"n_girders": n}
    d = build(basic_cfg).input_dict
    W = d[KEY_TS_OVERALL_WIDTH]
    assert d[KEY_TS_NO_OF_GIRDERS] == n
    assert d[KEY_TS_GIRDER_SPACING] == pytest.approx(W / n, abs=1e-4)
    assert d[KEY_TS_DECK_OVERHANG] == pytest.approx(W / n / 2, abs=1e-4)
    assert (n - 1) * d[KEY_TS_GIRDER_SPACING] + 2 * d[KEY_TS_DECK_OVERHANG] == pytest.approx(W, abs=1e-3)
    assert f"{KEY_MP_GIRDER_SECTIONAL_AREA}.G{n}.M1" in d
    assert not any(f".G{n + 1}." in k for k in d), "stale dynamic keys for a removed girder"


def test_spacing_and_overhang_modes(basic_cfg):
    basic_cfg["layout"] = {"n_girders": 4, "girder_spacing_m": 2.0}
    d = build(basic_cfg).input_dict
    assert d[KEY_TS_GIRDER_SPACING] == 2.0
    assert d[KEY_TS_DECK_OVERHANG] == pytest.approx((d[KEY_TS_OVERALL_WIDTH] - 3 * 2.0) / 2, abs=1e-4)
    basic_cfg["layout"] = {"n_girders": 4, "deck_overhang_m": 0.9}
    d = build(basic_cfg).input_dict
    assert d[KEY_TS_GIRDER_SPACING] == pytest.approx((d[KEY_TS_OVERALL_WIDTH] - 1.8) / 3, abs=1e-4)


def test_infeasible_layout_rejected(basic_cfg):
    basic_cfg["layout"] = {"n_girders": 12}       # spacing < 1.0 m minimum of the package solver
    with pytest.raises(InputValidationError):
        build(basic_cfg)


def test_custom_dimensions_reach_every_girder_with_consistent_properties(custom_cfg):
    built = build(custom_cfg)
    d = built.input_dict
    ref = GirderDims(D=1600, bf_top=400, tf_top=25, bf_bot=500, tf_bot=32, tw=12)
    props = section_properties(ref, 30.0, "gui")
    for gi in range(4):
        assert girder_dims(d, gi) == ref
        sfx = f".G{gi + 1}.M1"
        assert d[KEY_MP_GIRDER_SECTIONAL_AREA + sfx] == props[KEY_MP_GIRDER_SECTIONAL_AREA]
        assert float(d[KEY_MP_GIRDER_SECTIONAL_AREA + sfx]) == pytest.approx(ref.area_mm2() * 1e-6, rel=5e-3)
        assert d[f"member_properties.girder_details.section_input.web_depth{sfx}"] == 1543
    assert d[KEY_TS_DECK_THICKNESS] == 220.0
    assert d["geometry.design_mode"] == "Custom"


def test_full_precision_option(custom_cfg):
    custom_cfg["design"]["section_property_precision"] = "full"
    d = build(custom_cfg).input_dict
    iz = d[KEY_MP_GIRDER_SECTIONAL_IZ + ".G1.M1"]
    assert isinstance(iz, float) and not math.isclose(iz, float(f"{iz:.2e}"), rel_tol=1e-9)


def test_per_girder_override(custom_cfg):
    custom_cfg["design"]["per_girder"] = {"G1": {"bottom_flange_thickness_mm": 40}}
    d = build(custom_cfg).input_dict
    assert girder_dims(d, 0).tf_bot == 40 and girder_dims(d, 1).tf_bot == 32


def test_base_config_not_mutated(custom_cfg):
    snapshot = copy.deepcopy(custom_cfg)
    loaded = load_config(custom_cfg)
    frozen = copy.deepcopy(loaded.data)
    build_input(loaded)
    assert custom_cfg == snapshot and loaded.data == frozen


@pytest.mark.parametrize("mutate,fragment", [
    (lambda c: c["design"].update(mode="Optimized"), "Optimized"),
    (lambda c: c["bridge"].update(span_m=60.0), "Span"),
    (lambda c: c["design"]["girder"].update(total_depth_mm=40.0), "total_depth"),
    (lambda c: c.update(overrides={"typical_section.no_of_girders": 7}), "managed"),
    (lambda c: c["materials"].update(girder="E 999X"), "not in the material database"),
])
def test_invalid_inputs(custom_cfg, mutate, fragment):
    from osdagbridge_core.cli.plate_girder.errors import ConfigError
    mutate(custom_cfg)
    with pytest.raises((ConfigError, InputValidationError)) as ei:
        build(custom_cfg)
    assert fragment.lower() in ei.value.render().lower()


def test_missing_location_requires_explicit_permission(basic_cfg):
    del basic_cfg["location"]
    with pytest.raises(InputValidationError):
        build(basic_cfg)
    basic_cfg["analysis"] = {"allow_default_environment": True}
    built = build(basic_cfg)
    assert any("Z = 0.10" in a for a in built.assumptions)


def test_lateral_restraint_assumption_is_flagged(basic_cfg):
    assert any("Lateral restraint" in a and "ASSUMED (FW-LRF)" in a for a in build(basic_cfg).assumptions)


def test_provenance_records_sources(custom_cfg):
    custom_cfg["layout"]["n_girders"] = 5          # differs from the GUI seed (4), so the layout step changes it
    prov = {p["key"]: p["source"] for p in build(custom_cfg).provenance}
    assert prov[KEY_TS_DECK_THICKNESS].startswith("config")
    assert "layout" in prov[KEY_TS_GIRDER_SPACING]


def test_osi_round_trip_and_layering(custom_cfg, tmp_path):
    """A GUI-style .osi (YAML dump of input_dict) is accepted as-is, and structured sections layer on top."""
    import yaml
    d = build(custom_cfg).input_dict
    osi = tmp_path / "saved.osi"
    osi.write_text(yaml.dump(d))
    again = build_input(load_config(osi)).input_dict
    assert again == d
    layered = {"base_osi": str(osi), "layout": {"n_girders": 5},
               "design": {"mode": "Custom", "girder": custom_cfg["design"]["girder"]}}
    d5 = build(layered).input_dict
    assert d5[KEY_TS_NO_OF_GIRDERS] == 5 and girder_dims(d5, 4) == girder_dims(d, 0)


def test_osi_base_rejects_basic_geometry_changes(custom_cfg, tmp_path):
    import yaml
    osi = tmp_path / "saved.osi"
    osi.write_text(yaml.dump(build(custom_cfg).input_dict))
    with pytest.raises(InputValidationError):
        build({"base_osi": str(osi), "bridge": {"span_m": 35.0}})
