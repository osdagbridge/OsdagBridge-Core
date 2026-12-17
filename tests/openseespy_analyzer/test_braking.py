"""Braking per IRC:6-2017 clauses 211.2 and 211.3.

211.2 (a): one lane only - 20 % of the first train plus 10 % of the trains after it; where the
first train is not all on the span, 20 % of the loads actually on it. (b) more than two lanes:
as (a) for the first two lanes plus 5 % of the loads on the lanes beyond two. No impact.
211.3: acts parallel to the road, 1.2 m above it.

A Class A train carries 27 + 27 + 114 + 114 + 4 x 68 = 554 kN (Amendment 10).
"""

import pytest

from opensees_analyzer.analysis.results import CriticalPosition, VehiclePlacement
from opensees_analyzer.builder.assembly import build_bridge_model
from opensees_analyzer.irc6.braking import braking_force_kn
from opensees_analyzer.loads.braking_loads import braking_load_cases

pytest.importorskip("opensees_analyzer.solver.backend", reason="needs a finite element solver")
from opensees_analyzer.solver import backend  # noqa: E402

from tests.openseespy_analyzer.test_design_forces import BRIDGE  # noqa: E402

CLASS_A_KN = 554.0
CLASS_A_PITCH_M = 0.6 + 18.8 + 0.9 + 18.5


def _lanes(*trains_per_lane, impact=1.3, names=None):
    names = names or ["Class_A"] * len(trains_per_lane)
    vehicles = [
        VehiclePlacement(name, z_centre_m=3.0 + 3.5 * lane, x_front_m=trains[0], impact_factor=impact, train_x_front_m=tuple(trains))
        for lane, (name, trains) in enumerate(zip(names, trains_per_lane))
    ]
    return CriticalPosition("test", "maximum", 0.0, 0.0, 1.0, len(vehicles), "", vehicles, 0.0, [], [], 0.0)


def test_one_train_all_on_the_span():
    """20 % of 554 kN = 110.8 kN, and impact plays no part."""
    assert braking_force_kn(_lanes((5.0,)), span_m=35.0, skew=0.0) == pytest.approx(0.2 * CLASS_A_KN)


def test_part_of_the_first_train_off_the_span():
    """Front axle at 30 m: axles at 30, 31.1, 34.2 m are on (2.7 + 2.7 + 11.4 t); the rest is past the far end."""
    on_the_span_kn = 27.0 + 27.0 + 114.0

    assert braking_force_kn(_lanes((30.0,)), span_m=35.0, skew=0.0) == pytest.approx(0.2 * on_the_span_kn)


def test_a_train_following_the_first():
    """90 m span, two trains a pitch apart: 20 % of the first plus 10 % of the second."""
    assert braking_force_kn(_lanes((5.0, 5.0 + CLASS_A_PITCH_M)), span_m=90.0, skew=0.0) == pytest.approx(0.3 * CLASS_A_KN)


def test_two_lanes_count_one_lane_only():
    assert braking_force_kn(_lanes((5.0,), (5.0,)), span_m=35.0, skew=0.0) == pytest.approx(0.2 * CLASS_A_KN)


def test_three_lanes_add_five_percent_of_the_third():
    assert braking_force_kn(_lanes((5.0,), (5.0,), (5.0,)), span_m=35.0, skew=0.0) == pytest.approx(0.2 * CLASS_A_KN + 0.05 * CLASS_A_KN)


def test_a_70r_fills_the_first_two_lanes_so_both_class_a_lanes_are_beyond_two():
    """211.2(b) with Fig. 1 note 2 (a 70R occupies two lanes): 20 % of the 70R + 5 % of both Class A trains."""
    on_span = _lanes((5.0,), (5.0,), (5.0,), names=["Class_70R_Wheeled", "Class_A", "Class_A"])
    assert braking_force_kn(on_span, span_m=35.0, skew=0.0) == pytest.approx(0.2 * 1000.0 + 0.05 * 2 * CLASS_A_KN)


def test_the_first_two_lanes_are_taken_where_braking_is_largest():
    """Class A first with the 70R beyond two lanes gives 0.2 x 554 + 0.05 x 1000 = 160.8 kN, less than 70R first (255.4 kN)."""
    on_span = _lanes((5.0,), (5.0,), names=["Class_A", "Class_70R_Wheeled"])
    assert braking_force_kn(on_span, span_m=35.0, skew=0.0) == pytest.approx(0.2 * 1000.0 + 0.05 * CLASS_A_KN)


@pytest.fixture(scope="module")
def braking():
    model = build_bridge_model(BRIDGE)
    critical = _lanes((5.0,), (5.0,))
    return model, braking_load_cases(model, critical)


def _totals(case):
    with backend.solved(case.nodal_loads, case.element_loads, pattern=102):
        backend.calculate_reactions()
        tags = backend.node_tags()
        along_kn = sum(backend.node_reaction(node, 1) for node in tags)
        up_kn = sum(backend.node_reaction(node, 2) for node in tags)

    return along_kn, up_kn


def test_the_supports_take_the_braking_force(braking):
    _, cases = braking
    along_kn, up_kn = _totals(cases["forwards"])

    assert -along_kn == pytest.approx(cases.force_kn, rel=1e-9)
    assert abs(up_kn) < 1e-9 * cases.force_kn


def test_braking_acts_1_2_m_above_the_road(braking):
    """Taken to the deck nodes (slab mid-depth), the force carries a moment of F x (slab/2 + wearing course + 1.2 m)."""
    _, cases = braking
    lever_m = BRIDGE.deck.thickness_m / 2 + BRIDGE.wearing_course_thickness_m + 1.2
    case = cases["forwards"]

    assert sum(fx for _, fx, *_ in case.nodal_loads) == pytest.approx(cases.force_kn)
    assert sum(mz for *_, mz in case.nodal_loads) == pytest.approx(-lever_m * cases.force_kn)


def test_braking_either_way(braking):
    _, cases = braking

    assert [load[1] for load in cases["backwards"].nodal_loads] == pytest.approx([-load[1] for load in cases["forwards"].nodal_loads])


@pytest.mark.parametrize("height", [0., 1.2, 2.5])
def test_custom_braking_height_is_above_deck_top(height):
    model = build_bridge_model(BRIDGE)
    cases = braking_load_cases(model, _lanes((5.,)), height_above_deck_m=height)
    for direction, sign in (("forwards", 1.), ("backwards", -1.)):
        loads = cases[direction].nodal_loads
        assert sum(load[1] for load in loads) == pytest.approx(sign * cases.force_kn)
        assert sum(load[6] for load in loads) == pytest.approx(-sign * cases.force_kn * (height + BRIDGE.deck.thickness_m / 2))


@pytest.mark.parametrize("height", [-1., float("nan"), float("inf")])
def test_invalid_braking_height_is_rejected(height):
    with pytest.raises(ValueError, match="height_above_deck_m"):
        braking_load_cases(None, None, height_above_deck_m=height)
