"""From influence surface to design force, checked against real FE solves.

Three claims:

    a shear surface, and a composite moment surface away from midspan, are the response to a unit load,
    the live load built from a critical position gives back the response the search reported, and
    every girder gets its own answer.
"""

import pytest

from tests.openseespy_analyzer.slab_reading import VERTICAL, slab_moment_read_off_the_shells
from opensees_analyzer.analysis.critical_position import find_critical_position
from opensees_analyzer.analysis.influence_surface import InfluenceSolver
from opensees_analyzer.builder.assembly import build_bridge_model
from opensees_analyzer.loads.load_builders import live_load
from opensees_analyzer.loads.load_cases import LoadCase, apply_load_case
from opensees_analyzer.models.bridge import AddedDeadLoads, Bracing, BridgeInput, DeckSlab, Girders, MeshSettings
from opensees_analyzer.models.materials import Concrete, Steel
from opensees_analyzer.models.sections import PlateGirderSection
from opensees_analyzer.models.deck import DeckCrossSection

backend = pytest.importorskip("opensees_analyzer.solver.backend", reason="needs a finite element solver")

SPAN_M = 35.0
SHEAR_AT_END_I = 1
MOMENT_AT_END_I = 5
AXIAL_AT_END_I = 0
PROBE_NODES = [(3, 10), (6, 20), (12, 5), (12, 30), (20, 15)]
UNIT_LOAD_PATTERN = 99
LIVE_LOAD_PATTERN = 100
END_I_FORCE_TO_INTERNAL_FORCE = -1.0

CROSS_SECTION = DeckCrossSection.from_widths(
    {
        "footpath_left": 1.50,
        "kerb_left": 0.45,
        "carriageway_1": 4.50,
        "median": 0.60,
        "carriageway_2": 4.50,
        "kerb_right": 0.45,
        "footpath_right": 1.50,
    }
)

STEEL = Steel(elastic_modulus_mpa=200000.0, poissons_ratio=0.3, unit_weight_kn_m3=78.5)
CONCRETE = Concrete(elastic_modulus_mpa=32000.0, poissons_ratio=0.2, unit_weight_kn_m3=25.0)
ADDED_DEAD_LOADS = AddedDeadLoads(footpath_kpa=3.6, kerb_kn_per_m=3.24, median_kn_per_m=3.6, crash_barrier_kn_per_m=0.0, railing_kn_per_m=0.0)

BRIDGE = BridgeInput(
    span_m=SPAN_M,
    skew=0.0,
    cross_section=CROSS_SECTION,
    deck=DeckSlab(thickness_m=0.23, overhang_m=1.25, wearing_course_thickness_m=0.075),
    girders=Girders(
        count=5,
        section=PlateGirderSection(
            top_flange_width_m=0.550,
            top_flange_thickness_m=0.025,
            bottom_flange_width_m=0.650,
            bottom_flange_thickness_m=0.040,
            web_thickness_m=0.014,
            web_height_m=2.100,
        ),
    ),
    bracing=Bracing(station_count=7, area_m2=0.01, arrangement="XT"),
    mesh=MeshSettings(panels_between_braces=4, target_size_across_width_m=0.6),
    steel=STEEL,
    concrete=CONCRETE,
    wearing_course_unit_weight_kn_m3=22.0,
    added_dead_loads=ADDED_DEAD_LOADS,
)


def _read_directly(element, component, case, pattern_tag, lever_arm_m=0.0, model=None):
    """Internal force at end i; with a lever arm, the composite moment M + N e, and with the model, plus the girder's share of the
    slab's own bending (moment) or vertical shear (shear)."""
    with backend.solved(case.nodal_loads, case.element_loads, pattern=pattern_tag):
        forces = backend.element_local_forces(element)
        slab = 0.0
        if model is not None and component == MOMENT_AT_END_I and lever_arm_m:
            slab = slab_moment_read_off_the_shells(model, element)
        elif model is not None and component == SHEAR_AT_END_I:
            slab = slab_moment_read_off_the_shells(model, element, component=VERTICAL)
        return END_I_FORCE_TO_INTERNAL_FORCE * (forces[component] + lever_arm_m * forces[AXIAL_AT_END_I]) + slab


def _unit_load_response(deck, node, element, component, lever_arm_m=0.0, model=None):
    case = LoadCase("unit load", [(node, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0)])
    return _read_directly(element, component, case, UNIT_LOAD_PATTERN, lever_arm_m, model)


def _live_load_response(model, critical, surface, element, component, lever_arm_m):
    return _read_directly(element, component, live_load(model, critical, surface), LIVE_LOAD_PATTERN, lever_arm_m, model)


def _critical(surface, adverse="maximum"):
    return find_critical_position(surface, CROSS_SECTION, SPAN_M, adverse, BRIDGE.wearing_course_thickness_m)


@pytest.fixture(scope="module")
def built():
    """Every surface is solved first: nothing else may load the model while they are."""
    model = build_bridge_model(BRIDGE)
    deck = model.as_deck_model()
    solver = InfluenceSolver(deck)
    quarter_span = model.mesh.stations_along_span // 4
    outer_girder = 0
    middle_girder = BRIDGE.girders.count // 2
    lever_arm_m = model.composite_lever_arm_m()

    checks = {
        "outer girder, quarter-span moment": (
            model.element_of_girder_at(outer_girder, quarter_span), MOMENT_AT_END_I, lever_arm_m, solver.for_girder_composite_moment
        ),
        "outer girder, support shear": (
            model.element_of_girder_at(outer_girder, 0), SHEAR_AT_END_I, 0.0, solver.for_girder_shear
        ),
        "middle girder, support shear": (
            model.element_of_girder_at(middle_girder, 0), SHEAR_AT_END_I, 0.0, solver.for_girder_shear
        ),
    }
    for girder in range(BRIDGE.girders.count):
        checks[f"girder {girder}, midspan moment"] = (
            model.midspan_element_of_girder(girder), MOMENT_AT_END_I, lever_arm_m, solver.for_girder_composite_moment
        )

    surfaces = {name: solve(name, element) for name, (element, _, _, solve) in checks.items()}

    reciprocity = {}
    for name, (element, component, lever, _) in checks.items():
        for station_along, station_across in PROBE_NODES:
            node = deck.deck_nodes[(station_along, station_across)]
            from_the_surface = surfaces[name].influence_at(
                float(deck.length_mesh_m[station_along]), float(deck.width_mesh_m[station_across])
            )
            reciprocity[name, (station_along, station_across)] = (
                from_the_surface, _unit_load_response(deck, node, element, component, lever, model)
            )

    return model, checks, surfaces, reciprocity


@pytest.mark.parametrize(
    "name", ["outer girder, quarter-span moment", "outer girder, support shear", "middle girder, support shear"]
)
@pytest.mark.parametrize("probe", PROBE_NODES)
def test_reciprocity_away_from_midspan_and_for_shear(built, name, probe):
    *_, reciprocity = built
    from_the_surface, directly = reciprocity[name, probe]

    assert from_the_surface == pytest.approx(directly, rel=1e-8, abs=1e-10)


@pytest.mark.parametrize(
    "name", ["outer girder, quarter-span moment", "outer girder, support shear", "middle girder, support shear"]
)
def test_the_new_surfaces_are_not_trivially_zero(built, name):
    *_, reciprocity = built

    assert max(abs(directly) for (checked, _), (_, directly) in reciprocity.items() if checked == name) > 0.01


def test_midspan_is_one_of_the_stations(built):
    model, *_ = built
    midspan = model.mesh.stations_along_span // 2

    assert model.midspan_element_of_girder(1) == model.element_of_girder_at(1, midspan)


@pytest.mark.parametrize(
    "name", ["girder 0, midspan moment", "girder 2, midspan moment", "outer girder, support shear"]
)
@pytest.mark.parametrize("adverse", ["maximum", "minimum"])
def test_the_live_load_gives_back_the_searched_response(built, name, adverse):
    """The search adds up influence x load for vehicles, residual UDL and footway; the FE model must agree when the load is really applied."""
    model, checks, surfaces, _ = built
    element, component, lever, _ = checks[name]
    critical = _critical(surfaces[name], adverse)

    directly = _live_load_response(model, critical, surfaces[name], element, component, lever)

    # an axle standing exactly on the bearing line reaches the girder only through the 1e10 kN/m bearing spring,
    # whose give is solved to about 1e-6 kN per kN - hence the 1 N absolute allowance
    assert directly == pytest.approx(critical.response, rel=1e-6, abs=1e-3)


def test_each_girder_gets_its_own_critical_position(built):
    """The outer girder is loaded by vehicles near its edge, the middle one by vehicles near the centre."""
    _, _, surfaces, _ = built
    worst = {
        girder: _critical(surfaces[f"girder {girder}, midspan moment"])
        for girder in range(BRIDGE.girders.count)
    }

    responses = [worst[girder].response for girder in worst]
    assert len({round(float(response), 6) for response in responses}) > 1
    outer_vehicle_m = min(placed.z_centre_m for placed in worst[0].vehicles)
    middle_vehicle_m = min(placed.z_centre_m for placed in worst[BRIDGE.girders.count // 2].vehicles)
    assert outer_vehicle_m <= middle_vehicle_m


def test_a_load_case_after_the_surfaces_is_not_polluted_by_them(built):
    """Influence solves leave the model deflected; a load case solved next must not see that."""
    from opensees_analyzer.postprocess.girder_response import analyze_load_case

    model, checks, surfaces, _ = built
    element, *_ = checks["girder 2, midspan moment"]
    surface = surfaces["girder 2, midspan moment"]
    critical = _critical(surface)
    midspan = model.mesh.stations_along_span // 2
    solver = InfluenceSolver(model.as_deck_model())
    solver.for_girder_composite_moment("pollute the model first", element)

    forces = analyze_load_case(model, live_load(model, critical, surface))

    assert forces[2].composite_moment_kn_m[midspan] == pytest.approx(critical.response, rel=1e-6)


def test_a_load_case_refuses_to_run_on_top_of_another(built):
    from opensees_analyzer.errors import OtherLoadsStillActiveError
    from opensees_analyzer.postprocess.girder_response import analyze_load_case

    model, _, surfaces, _ = built
    surface = surfaces["girder 2, midspan moment"]
    critical = _critical(surface)
    apply_load_case(LoadCase("other active case"), pattern_tag=UNIT_LOAD_PATTERN)
    try:
        with pytest.raises(OtherLoadsStillActiveError):
            analyze_load_case(model, live_load(model, critical, surface))
    finally:
        backend.remove_loads(UNIT_LOAD_PATTERN)


def test_girder_forces_use_one_sign_along_the_whole_girder(built):
    """Shear just inside the support and at the support itself must agree in sign."""
    from opensees_analyzer.loads.load_cases import LoadCase
    from opensees_analyzer.postprocess.girder_response import analyze_load_case

    model, *_ = built
    midspan = model.mesh.stations_along_span // 2
    downwards_at_midspan = LoadCase("point", nodal_loads=[
        (model.deck_nodes[midspan, model.mesh.width_station_of_girder(2)], 0.0, -100.0, 0.0, 0.0, 0.0, 0.0)
    ])

    forces = analyze_load_case(model, downwards_at_midspan)[2]

    assert forces.shear_kn[0] * forces.shear_kn[1] > 0
    assert forces.moment_kn_m[midspan] > 0, "sagging is positive"


def test_composite_moment_surface_is_the_response_to_a_unit_load():
    """Composite moment = steel moment + steel axial force x its lever arm to the slab mid-plane + the girder's share of the slab's own bending."""
    from opensees_analyzer.builder.assembly import girder_centroid_level_m

    model = build_bridge_model(BRIDGE)
    deck = model.as_deck_model()
    element = model.midspan_element_of_girder(1)
    surface = InfluenceSolver(deck).for_girder_composite_moment("girder 1, composite midspan moment", element)
    lever_arm_m = -girder_centroid_level_m(model.bridge, model.girder)

    for station_along, station_across in PROBE_NODES:
        node = deck.deck_nodes[(station_along, station_across)]
        steel_moment = _unit_load_response(deck, node, element, MOMENT_AT_END_I)
        steel_axial = _unit_load_response(deck, node, element, AXIAL_AT_END_I)
        composite = _unit_load_response(deck, node, element, MOMENT_AT_END_I, lever_arm_m, model)
        slab = composite - steel_moment - lever_arm_m * steel_axial
        from_the_surface = surface.influence_at(float(deck.length_mesh_m[station_along]), float(deck.width_mesh_m[station_across]))
        assert from_the_surface == pytest.approx(steel_moment + lever_arm_m * steel_axial + slab, rel=1e-8, abs=1e-10)


def test_composite_moments_of_all_girders_add_up_to_statics():
    """A point load P at midspan of a simple span makes P L / 4 across the whole deck.

    The girders' composite moments carry nearly all of it; the slab's own plate bending the rest.
    """
    from opensees_analyzer.loads.load_cases import LoadCase
    from opensees_analyzer.postprocess.girder_response import analyze_load_case

    model = build_bridge_model(BRIDGE)
    midspan = model.mesh.stations_along_span // 2
    load_kn = 100.0
    point = LoadCase("point", nodal_loads=[(model.deck_nodes[midspan, model.mesh.width_station_of_girder(1)], 0.0, -load_kn, 0.0, 0.0, 0.0, 0.0)])

    forces = analyze_load_case(model, point)
    carried_by_the_girders = sum(forces[girder].composite_moment_kn_m[midspan] for girder in forces)
    steel_alone = sum(forces[girder].moment_kn_m[midspan] for girder in forces)

    assert carried_by_the_girders == pytest.approx(load_kn * SPAN_M / 4, rel=0.01)
    assert steel_alone < 0.5 * load_kn * SPAN_M / 4, "the steel alone must not look like the whole section"


def test_long_term_concrete_leaves_more_to_the_steel():
    """Creep softens the slab, so under a sustained load the steel carries more of the moment."""
    from opensees_analyzer.loads.load_cases import LoadCase
    from opensees_analyzer.utils.constants import LONG_TERM
    from opensees_analyzer.postprocess.girder_response import analyze_load_case

    steel_moment = {}
    for load_duration in ("short_term", LONG_TERM):
        model = build_bridge_model(BRIDGE, load_duration=load_duration)
        midspan = model.mesh.stations_along_span // 2
        point = LoadCase("point", nodal_loads=[(model.deck_nodes[midspan, model.mesh.width_station_of_girder(1)], 0.0, -100.0, 0.0, 0.0, 0.0, 0.0)])
        forces = analyze_load_case(model, point)
        steel_moment[load_duration] = forces[1].moment_kn_m[midspan]
        assert sum(forces[g].composite_moment_kn_m[midspan] for g in forces) == pytest.approx(100.0 * SPAN_M / 4, rel=0.01)

    assert steel_moment[LONG_TERM] > steel_moment["short_term"]


def test_a_k_braced_bridge_builds():
    k_braced = BridgeInput(**{**BRIDGE.__dict__, "bracing": Bracing(station_count=7, area_m2=0.01, arrangement="KT")})

    model = build_bridge_model(k_braced)

    assert len(model.k_brace_nodes) == (BRIDGE.girders.count - 1) * 7


def test_this_bridge_exercises_both_area_loads(built):
    _, _, surfaces, _ = built
    critical = _critical(surfaces["girder 0, midspan moment"])

    assert critical.residual_udl_strips and critical.footway_strips and critical.footway_response != 0.0


# the moment sections are close enough that the replayed governing state cannot peak far above the design value
def test_moment_sections_are_finely_spaced():
    from opensees_analyzer.postprocess.design_values import MOMENT_SECTIONS_OFF_MIDSPAN
    assert max(b - a for a, b in zip(MOMENT_SECTIONS_OFF_MIDSPAN, MOMENT_SECTIONS_OFF_MIDSPAN[1:])) == pytest.approx(0.01)
