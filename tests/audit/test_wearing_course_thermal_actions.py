"""Issue #94, as the Engineering Lead decided:
- Fig. 16b: h2 = 0.4 m is measured from the slab bottom h, and the reverse difference holds 8 C down to the bottom of the section.
- A wearing course other than 50 mm is warned about: IRC:6 gives the profiles for 50 mm only.
- Thermal stresses enter every combination with thermal in it, by its thermal factor; only the SLS stress check reads them.
"""
import sys
from pathlib import Path

import pytest

from opensees_analyzer.irc6.temperature import COOLING, HEATING, temperature_difference_profiles

sys.path.insert(0, str(Path(__file__).parents[1] / "integration"))
from analyzer_helper import supported_input  # noqa: E402
from test_opensees_analyzer import prepared  # noqa: E402
from osdagbridge_core.utils import common as C  # noqa: E402
from osdagbridge_core.bridge_types.plate_girder.designer import BridgeConfig, IRC22CapacityCalculator  # noqa: E402
from osdagbridge_core.solvers.opensees_analyzer.unsupported_inputs import simplifications  # noqa: E402


# hand-read from Fig. 16b: (depth from slab top m, C); reverse holds -8 C below the last point
@pytest.mark.parametrize("slab_m,heating,cooling", [
    (0.20, [(0, 18.0), (0.12, 4.0), (0.60, 0)], [(0, -4.4), (0.12, 0), (0.20, 0), (0.60, -8.0)]),
    (0.25, [(0, 19.25), (0.15, 4.0), (0.65, 0)], [(0, -5.6), (0.15, 0), (0.25, 0), (0.65, -8.0)]),
    (0.30, [(0, 20.5), (0.18, 4.0), (0.70, 0)], [(0, -6.8), (0.18, 0), (0.30, 0), (0.70, -8.0)]),
])
def test_fig_16b_profiles(slab_m, heating, cooling):
    profiles = temperature_difference_profiles(slab_m)
    assert [p for pair in profiles[HEATING] for p in pair] == pytest.approx([p for pair in heating for p in pair])
    assert [p for pair in profiles[COOLING] for p in pair] == pytest.approx([p for pair in cooling for p in pair])


@pytest.mark.parametrize("thickness_mm,warned", [(50.0, False), (40.0, True), (75.0, True), (0.0, True)])
def test_a_wearing_course_other_than_50_mm_is_warned_about(thickness_mm, warned):
    b = prepared(supported_input())
    b.input_dict[C.KEY_WC_THICKNESS] = thickness_mm
    notes = [n for n in simplifications(b) if "wearing course" in n]
    assert bool(notes) == warned
    if warned:
        assert "50 mm" in notes[0] and "does not provide" in notes[0]


@pytest.fixture(scope="module")
def calculator():
    b = prepared(supported_input())
    return IRC22CapacityCalculator(BridgeConfig.from_plate_girder_bridge(b, 0))


THERMAL = {"slab_top": -2.0, "rebar": -1.0, "steel_top": 4.0, "steel_bottom": 3.0}


def test_thermal_stresses_add_to_the_moments(calculator):
    beff = calculator.compute_effective_width()["beff_mm"]
    plain = calculator.compute_sls_stresses(beff, 3000.0, 500.0)
    hot = calculator.compute_sls_stresses(beff, 3000.0, 500.0, thermal_MPa=THERMAL)
    # tension positive in, so a compressed slab top gets 2 MPa more compression and the steel bottom 3 MPa more tension
    assert hot["sigma_c_MPa"] == pytest.approx(plain["sigma_c_MPa"] + 2.0, abs=1e-3)
    assert hot["fbt_MPa"] == pytest.approx(plain["fbt_MPa"] + 3.0, abs=1e-3)


def test_each_check_takes_its_own_worst_combination_and_case(calculator):
    beff = calculator.compute_effective_width()["beff_mm"]
    scaled = lambda factor: {"positive difference": {k: factor * v for k, v in THERMAL.items()}}
    candidates = [
        {"combination": "rare, live leading", "M_sls_kNm": 3000.0, "M_sls_stages_kNm": None, "thermal_MPa": scaled(0.6)},
        {"combination": "rare, thermal leading", "M_sls_kNm": 2900.0, "M_sls_stages_kNm": None, "thermal_MPa": scaled(1.0)},
        {"combination": "rare, special vehicle", "M_sls_kNm": 1000.0, "M_sls_stages_kNm": None, "thermal_MPa": {}},
    ]
    runs = [calculator.compute_sls_stresses(beff, c["M_sls_kNm"], 500.0, thermal_MPa=t)
            for c in candidates for t in [None, *c["thermal_MPa"].values()]]
    worst = calculator.compute_worst_sls_stresses(beff, candidates, 500.0)
    # by hand: each check's own maximum over every combination and thermal case
    assert worst["sigma_c_MPa"] == pytest.approx(max(r["sigma_c_MPa"] for r in runs))
    assert worst["fe_max_MPa"] == pytest.approx(max(r["fe_max_MPa"] for r in runs))
    assert worst["sigma_rebar_MPa"] == pytest.approx(max(r["sigma_rebar_MPa"] for r in runs))
    # the slab top is squeezed most by the thermal-leading combination's full thermal stress
    assert (worst["concrete_combination"], worst["concrete_thermal_case"]) == ("rare, thermal leading", "positive difference")


def test_relieving_thermal_stresses_are_ignored(calculator):
    beff = calculator.compute_effective_width()["beff_mm"]
    relieving = {"positive difference": {k: -v for k, v in THERMAL.items()}}
    alone = calculator.compute_sls_stresses(beff, 3000.0, 500.0)
    worst = calculator.compute_worst_sls_stresses(
        beff, [{"combination": "rare", "M_sls_kNm": 3000.0, "M_sls_stages_kNm": None, "thermal_MPa": relieving}], 500.0)
    assert worst["fe_max_MPa"] >= alone["fe_max_MPa"] - 1e-9
