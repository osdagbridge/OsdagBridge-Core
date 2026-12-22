import copy
import itertools

from opensees_analyzer.analysis.along_span import vehicle_responses
from opensees_analyzer.analysis.critical_position import find_critical_position, rank_all_positions
from opensees_analyzer.analysis.fatigue import fatigue_range
from opensees_analyzer.helpers import DEFAULT_SAMPLING, adverse_sign
from opensees_analyzer.analysis.influence_surface import InfluenceSolver, response_to_load_case
from opensees_analyzer.builder.assembly import BEARING_VERTICAL_STIFFNESS_KN_PER_M, build_bridge_model
from opensees_analyzer.irc6.combinations import applied_factors, check_unique_names, design_value, irc6_combinations
from opensees_analyzer.irc6.seismic import combine_directions
from opensees_analyzer.irc6.temperature import effective_temperature_range, temperature_difference_profiles
from opensees_analyzer.postprocess import progress
from opensees_analyzer.loads.braking_loads import BrakingField, braking_load_cases
from opensees_analyzer.loads.custom_loads import custom_load_cases
from opensees_analyzer.loads.load_builders import live_load
from opensees_analyzer.loads.load_cases import LoadCase
from opensees_analyzer.loads.seismic_loads import seismic_load_cases
from opensees_analyzer.loads.wind_loads import WITH_LIVE_LOAD, WITHOUT_LIVE_LOAD, wind_load_cases
from opensees_analyzer.postprocess.girder_response import STAGE_IS_FACTORED_AS, dead_load_forces
from opensees_analyzer.postprocess.parallel import analysis_for
from opensees_analyzer.postprocess.thermal_stresses import free_bearing_movement_m, primary_thermal_stresses
from opensees_analyzer.utils.constants import (
    BEARING_REACTION,
    BIGGER_IS_WORSE,
    BOTH_WAYS,
    DEAD,
    LIVE,
    MAX_MOMENT,
    MIDSPAN_DEFLECTION,
    RESPONSES,
    SEISMIC,
    SMALLER_IS_WORSE,
    SUPPORT,
    SUPPORT_SHEAR,
    SURFACING,
    THERMAL,
    WIND,
)

NO_EFFECT = 0.0
# a numerical safety margin (relative, with a floor of 1 kN or kN m), not an IRC value: about 1000 times the measured gap
ESTIMATE_MARGIN = 1e-9
# the maximum live moment on a simply supported span stands a little off midspan, so the moment is checked at midspan and at
# these fractions of the span towards the first bearing. Unequal sections also check the mirrored stations and far bearing.
MOMENT_SECTIONS_OFF_MIDSPAN = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06)
BOTH_DIRECTIONS = (BIGGER_IS_WORSE, SMALLER_IS_WORSE)
WIND_SIDES = ("from the left", "from the right")


class GoverningValue:
    # the governing design value, the combination it came from, each group's share, the station along the girder where it governs,
    # and the factor applied to each group
    def __init__(self, value, combination, adverse, shares, at_m, factors=None):
        self.value = value
        self.factors = factors
        self.combination = combination
        self.adverse = adverse
        self.shares = shares
        self.at_m = at_m

    # plain dict for the JSON output
    def to_dict(self):
        return self.__dict__


class DesignValues:
    # design values for every girder, response and limit state, plus the dead load by stage, deflections, fatigue ranges,
    # the live shear range, temperature, the surfaces, critical positions and stations behind the live load, and the surface
    # and critical position at every design place
    def __init__(self, girders, dead, deflections, fatigue, live_shear_range_kn, thermal, surfaces, criticals, stations,
                 fatigue_stresses_mpa, combinations, braking, place_surfaces, place_criticals):
        self.girders = girders
        self.dead = dead
        self.deflections = deflections
        self.fatigue = fatigue
        self.live_shear_range_kn = live_shear_range_kn
        self.thermal = thermal
        self.surfaces = surfaces
        self.criticals = criticals
        self.stations = stations
        self.fatigue_stresses_mpa = fatigue_stresses_mpa
        self.combinations = combinations
        self.braking = braking
        self.place_surfaces = place_surfaces
        self.place_criticals = place_criticals

    # the girder with the biggest value for this response and limit state
    def governing(self, response, limit_state, adverse):
        return max(((girder, by_response[response][limit_state][adverse]) for girder, by_response in self.girders.items()), key=lambda pair: abs(pair[1].value))


class SharedAnalysis:
    # what girder and brace design values both read, built once: dead load stages, the composite model and its influence solver,
    # the wind and custom load cases, and the combinations
    def __init__(self, dead, model, solver, wind_cases, custom_forces, combinations, work=None):
        self.dead = dead
        self.work = work
        self.model = model
        self.solver = solver
        self.wind_forces = wind_cases if wind_cases is not None else {}
        self.custom_forces = custom_forces
        self.combinations = combinations


# solve the dead load stages, build the composite model and its solver, and make the wind and custom load cases once
# dead: the dead load stages already solved for this bridge, by a parent whose worker builds its own model
def shared_analysis(bridge, wind, custom_loads, custom_combinations, *, work=None, dead=None):
    if dead is None and work is None:
        dead = dead_load_forces(bridge)
    model = build_bridge_model(bridge)
    solver = InfluenceSolver(model.as_deck_model())
    if work is not None:
        work.start(model)
        dead = work.dead.result()
    wind_cases = wind_load_cases(model, wind) if wind is not None else None
    custom_forces = custom_load_cases(model, custom_loads)
    combinations = irc6_combinations(wind_cases.speed_at_deck_mps if wind_cases is not None else None) + list(custom_combinations)
    check_unique_names(combinations)
    return SharedAnalysis(dead, model, solver, wind_cases, custom_forces, combinations, work)


# unfactored effects of every load group on one target, a girder place or a brace member, read as read(forces, *target);
# braking details are kept under (*target_key, adverse). A load not in this analysis is an explicit 0 (Annex B para 3(i) combines
# every load): wind or seismic when the site has none, and temperature always - on a span with one pinned and one free bearing a
# temperature change or Fig. 16b gradient is unrestrained, so it gives no girder moment, shear or reaction (Table B.2 note 5);
# its primary stresses are worked out apart (thermal_results).
def load_effects(analysis, dead_stages, live, read, target, target_key, seismic, braking_height_above_deck_m, braking):
    effects = {
        DEAD: sum(read(dead_stages[stage], *target) for stage in dead_stages if STAGE_IS_FACTORED_AS[stage] == DEAD),
        SURFACING: sum(read(dead_stages[stage], *target) for stage in dead_stages if STAGE_IS_FACTORED_AS[stage] == SURFACING),
        LIVE: [live_with_braking(analysis.model, live[adverse], read, *target, height_above_deck_m=braking_height_above_deck_m,
                                 details=braking.setdefault((*target_key, adverse), {})) for adverse in BOTH_DIRECTIONS],
    }
    effects[WIND] = wind_alternatives(analysis.wind_forces, read, *target, with_the_live_load=False) if analysis.wind_forces else NO_EFFECT
    effects[THERMAL] = NO_EFFECT
    effects[SEISMIC] = NO_EFFECT
    if seismic is not None:
        place = target[1]
        for_bearing = isinstance(place, tuple) and place[0] == BEARING_REACTION
        masses = [live[BIGGER_IS_WORSE]] + ([live[BIGGER_IS_WORSE].searched] if live[BIGGER_IS_WORSE].searched is not None else [])
        effects[SEISMIC] = []
        for mass in masses:
            own = seismic_load_cases(analysis.model, seismic, mass, for_bearing=for_bearing)
            effects[SEISMIC] += combine_directions(*[read(own[name], *target) for name in ("longitudinal", "transverse", "vertical") if name in own])
    for group, forces in analysis.custom_forces.items():
        effects[group] = add_to(effects.get(group, NO_EFFECT), read(forces, *target))
    return effects


# every load on every girder, combined per IRC:6 Annex B, at every place a design value is read
def girder_design_values(bridge, wind=None, seismic=None, temperature=None, custom_loads=(), custom_combinations=(),
                         *, braking_height_above_deck_m=None, workers=None):
    with analysis_for(bridge, wind, custom_loads, custom_combinations, workers, girders=True) as analysis:
        return girder_values(analysis, bridge, seismic, temperature, braking_height_above_deck_m)


# girder design values from an analysis already set up
# worst traffic and fatigue range on one place's deck ordinates, in a search worker
def search_place(surface, place, cross_section, span_m, wearing_course_thickness_m):
    criticals = {adverse: find_critical_position(surface, cross_section, span_m, adverse, wearing_course_thickness_m) for adverse in BOTH_DIRECTIONS}
    fatigue = fatigue_range(surface, cross_section, span_m, DEFAULT_SAMPLING) if place[0] in (MAX_MOMENT, SUPPORT_SHEAR) else None
    vehicle_responses.cache_clear()  # finished with this surface's grids
    return criticals, fatigue


# every traffic arrangement for one girder's midspan deflection, in a search worker
def search_deflection(surface, cross_section, span_m, wearing_course_thickness_m):
    ranked = rank_all_positions(surface, cross_section, span_m, BIGGER_IS_WORSE, wearing_course_thickness_m)
    vehicle_responses.cache_clear()
    return ranked


# fatigue range on one flange-stress surface, in a search worker
def search_stress(surface, at_m, cross_section, span_m):
    stress = fatigue_range(surface, cross_section, span_m, DEFAULT_SAMPLING).located_at(at_m)
    vehicle_responses.cache_clear()
    return stress


# one direction's worst traffic for a place searched in this process; the place is counted done with its last direction
def searched_here(surface, bridge, adverse):
    found = find_critical_position(surface, bridge.cross_section, bridge.span_m, adverse, bridge.wearing_course_thickness_m)
    if adverse == BOTH_DIRECTIONS[-1]:
        progress.step()
    return found


def girder_values(analysis, bridge, seismic, temperature, braking_height_above_deck_m):
    dead, model, solver = analysis.dead, analysis.model, analysis.solver
    girders = range(bridge.girders.count)
    places = places_to_design(model)
    work = analysis.work
    progress.start(len(girders) * len(places))  # each place counted once it is solved and searched
    surfaces = {(girder, place): progress.passing(work.places[girder, place].result()[0]) if work is not None else surface_for(solver, model, girder, place) for girder in girders for place in places}
    deflection_surfaces = {girder: work.deflections[girder].result()[0] if work is not None else solver.for_deflection(f"girder {girder}, {MIDSPAN_DEFLECTION}", midspan_deck_node_over(model, girder)) for girder in girders}

    live = {(girder, place, adverse): work.places[girder, place].result()[1][adverse] if work is not None else searched_here(surfaces[girder, place], bridge, adverse) for girder in girders for place in places for adverse in BOTH_DIRECTIONS}
    read = reader(surfaces)
    searched = dict(live)
    live = with_other_places_traffic(model, live, surfaces, places, girders)
    by_place, combinations_at_place, braking = {}, {}, {}
    for girder in girders:
        for place in places:
            settled = settle_braking(model, {adverse: live[girder, place, adverse] for adverse in BOTH_DIRECTIONS}, read, (girder, place), braking_height_above_deck_m,
                                     surfaces[girder, place])
            live.update({(girder, place, adverse): critical for adverse, critical in settled.items()})
            effects = load_effects(analysis, dead.stages, settled, read,
                                   (girder, place), (girder, place), seismic, braking_height_above_deck_m, braking)
            by_place[girder, place], combinations_at_place[girder, place] = governing_by_limit_state(
                effects, analysis.combinations, analysis.wind_forces, read, girder, place, model.mesh.length_mesh_m[place[1]])
    results = {girder: {response: worst_over_places([by_place[girder, place] for place in places if place[0] == response]) for response in RESPONSES} for girder in girders}
    combined = {girder: {response: worst_over_places([combinations_at_place[girder, place] for place in places if place[0] == response]) for response in RESPONSES} for girder in girders}
    surfaces_out, criticals, stations = worst_live_places(live, surfaces, places, girders)
    deflections = {}
    for girder in girders:
        ranked = work.deflections[girder].result()[1] if work is not None else rank_all_positions(deflection_surfaces[girder], bridge.cross_section, bridge.span_m, BIGGER_IS_WORSE, bridge.wearing_course_thickness_m)
        deflections[girder], without_footway = girder_deflection(ranked, dead, girder, model)
        surfaces_out[girder, MIDSPAN_DEFLECTION, BIGGER_IS_WORSE] = deflection_surfaces[girder]
        criticals[girder, MIDSPAN_DEFLECTION, BIGGER_IS_WORSE] = without_footway
        stations[girder, MIDSPAN_DEFLECTION, BIGGER_IS_WORSE] = model.mesh.stations_along_span // 2
    fatigue = {girder: fatigue_ranges(surfaces, girder, places, bridge, model, work) for girder in girders}
    fatigue_stresses = {girder: fatigue_stress_ranges(solver, girder, places, bridge, model, work) for girder in girders}
    live_shear_range_kn = {girder: max(max(searched[girder, place, BIGGER_IS_WORSE].response, 0.0) - min(searched[girder, place, SMALLER_IS_WORSE].response, 0.0)
                                     for place in places if place[0] == SUPPORT_SHEAR)
                           for girder in girders}
    return DesignValues(results, dead, deflections, fatigue, live_shear_range_kn, thermal_results(bridge, temperature), surfaces_out, criticals, stations,
                        fatigue_stresses, combined, braking, surfaces, live)


# Each place's search samples positions, so the worst traffic found for another girder or section can be slightly worse here
# (an edge girder's midspan moment 0.12 % above its own search: 35 m, four girders, 0.5 m elements). Every place's worst traffic for
# the same response rides along here as an alternative, rebuilt on this place's surface (its UDL and footway patches where they
# hurt here, as the replay builds it); settle_braking keeps the worst.
def with_other_places_traffic(model, live, surfaces, places, girders):
    widened = {}
    for (girder, place, adverse), own in live.items():
        others = [live[g, p, adverse] for g in girders for p in places if p[0] == place[0] and (g, p) != (girder, place)]
        widened[girder, place, adverse] = copy.copy(own)
        widened[girder, place, adverse].alternatives = own.alternatives + [placed_here(model, other, surfaces[girder, place]) for other in others]
    return widened


# a placement found for another place, read on this surface
def placed_here(model, critical, surface):
    here = copy.copy(critical)
    here.alternatives, here.searched = [], None
    here.response = response_to_load_case(surface, live_load(model, critical, surface))
    here.response_before_reduction = here.response / critical.lane_reduction
    return here


# (response, station) of every place a design value is read; unequal girders check both ends
def places_to_design(model):
    stations_m = model.mesh.length_mesh_m
    span_m = stations_m[-1] - stations_m[0]
    moment_stations = sorted({int(abs(stations_m - (span_m / 2 - fraction * span_m)).argmin()) for fraction in MOMENT_SECTIONS_OFF_MIDSPAN})
    ends = [SUPPORT]
    if any(vars(girder) != vars(model.girders[0]) for girder in model.girders[1:]):
        # Unequal girders can break point symmetry on a skewed deck.
        moment_stations = sorted(set(moment_stations) | {len(stations_m) - 1 - station for station in moment_stations})
        ends.append(len(stations_m) - 1)
    return [(MAX_MOMENT, station) for station in moment_stations] + [(response, end) for response in (SUPPORT_SHEAR, BEARING_REACTION) for end in ends]


# the influence surface for one place on one girder
def surface_for(solver, model, girder, place):
    response, station = place
    name = f"girder {girder}, {response} at {model.mesh.length_mesh_m[station]:.3f} m"
    if response == MAX_MOMENT:
        return solver.for_girder_composite_moment(name, model.element_of_girder_at(girder, station))
    if response == SUPPORT_SHEAR:
        far_end = station == model.mesh.stations_along_span - 1
        element = model.element_of_girder_at(girder, station - 1 if far_end else station)
        return solver.for_girder_shear(name, element, end="j" if far_end else "i")
    return solver.for_bearing_reaction(name, model.bearings[girder, station], BEARING_VERTICAL_STIFFNESS_KN_PER_M)


# the deck node over a girder at midspan
def midspan_deck_node_over(model, girder):
    return model.deck_nodes[model.mesh.stations_along_span // 2, model.mesh.width_station_of_girder(girder)]


# a function that reads one place on one girder off a load case (by reciprocity) or off solved girder forces
def reader(surfaces):

    # the response at this place
    def read(forces, girder, place):
        if isinstance(forces, LoadCase):
            return response_to_load_case(surfaces[girder, place], forces)
        response, station = place
        if response == MAX_MOMENT:
            return float(forces[girder].composite_moment_kn_m[station])
        if response == SUPPORT_SHEAR:
            return float(forces[girder].shear_kn[station])
        return forces[girder].reaction_kn if station == SUPPORT else forces[girder].end_reaction_kn
    return read


# for each named combination or limit state and direction, the most adverse value over the places of one response
def worst_over_places(governing_at_each_place):
    worst = {}
    for governing in governing_at_each_place:
        for limit_state, by_direction in governing.items():
            for adverse, value in by_direction.items():
                best = worst.setdefault(limit_state, {}).get(adverse)
                if best is None or adverse_sign(adverse) * value.value > adverse_sign(adverse) * best.value:
                    worst[limit_state][adverse] = value
    return worst


# for each girder, response and direction, the place whose live load is most adverse: its surface, critical position and station
def worst_live_places(live, surfaces, places, girders):
    surfaces_out, criticals, stations = {}, {}, {}
    for girder in girders:
        for response in RESPONSES:
            for adverse in BOTH_DIRECTIONS:
                place = max((p for p in places if p[0] == response), key=lambda p: adverse_sign(adverse) * live[girder, p, adverse].response)
                surfaces_out[girder, response, adverse] = surfaces[girder, place]
                criticals[girder, response, adverse] = live[girder, place, adverse]
                stations[girder, response, adverse] = place[1]
    return surfaces_out, criticals, stations


# IRC:22 deflections at midspan: live load with impact but without the footway load (which the clause lets you leave out),
# each dead load stage, and the total; also the live critical position without its footway, for tracing
def girder_deflection(ranked, dead, girder, model):
    worst = max(ranked, key=lambda position: position.response - position.footway_response * position.lane_reduction)
    without_footway = copy.copy(worst)
    without_footway.response = worst.response - worst.footway_response * worst.lane_reduction
    without_footway.response_before_reduction = worst.response_before_reduction - worst.footway_response
    without_footway.footway_response, without_footway.footway_strips = 0.0, []
    midspan = model.mesh.stations_along_span // 2
    dead_m = {stage: float(forces[girder].deflection_m[midspan]) for stage, forces in dead.stages.items()}
    return {"live_m": without_footway.response, "dead_m": dead_m, "total_m": sum(dead_m.values()) + without_footway.response}, without_footway


# clause 204.6 fatigue ranges on one girder: the moment range at the worst section near midspan, and the shear range at the bearing
def fatigue_ranges(surfaces, girder, places, bridge, model, work=None):
    ranges = {}
    for response in (MAX_MOMENT, SUPPORT_SHEAR):
        found = [(work.places[girder, place].result()[2] if work is not None else fatigue_range(surfaces[girder, place], bridge.cross_section, bridge.span_m, DEFAULT_SAMPLING), place) for place in places if place[0] == response]
        worst, place = max(found, key=lambda pair: pair[0].range)
        ranges[response] = worst.located_at(float(model.mesh.length_mesh_m[place[1]]))
    return ranges


# Search each flange face independently: the line with the worst moment need not give the worst steel stress.
def fatigue_stress_ranges(solver, girder, places, bridge, model, work=None):
    ranges = {}
    section = model.girders[girder]
    for face, y_m in (("steel top", section.depth_m), ("steel bottom", 0.0)):
        found = []
        for response, station in places:
            if response != MAX_MOMENT:
                continue
            stress = work.stresses[girder, face, station].result() if work is not None else fatigue_stress(solver, model, bridge, girder, face, y_m, station)
            found.append(stress)
        ranges[face] = max(found, key=lambda stress: stress.range)
    return ranges


# fatigue range at one flange face and station
def fatigue_stress(solver, model, bridge, girder, face, y_m, station):
    surface = stress_surface(solver, model, girder, face, y_m, station)
    stress = fatigue_range(surface, bridge.cross_section, bridge.span_m, DEFAULT_SAMPLING)
    return stress.located_at(float(model.mesh.length_mesh_m[station]))


# one flange-stress surface before its fatigue search
def stress_surface(solver, model, girder, face, y_m, station):
    return solver.for_girder_stress_mpa(f"girder {girder}, {face} stress at {model.mesh.length_mesh_m[station]:.3f} m", model.element_of_girder_at(girder, station), model.girders[girder], y_m)


# of each direction's candidate placements (the search's worst and every other arrangement's worst), the one whose live load plus
# braking is worst: vehicles 'occupy any position which will produce maximum load effects' (cl. 204.1.2) and braking is part of them
# With the solved surface, each candidate's total is first estimated from its braking field and only those within a margin of the
# worst estimate are worked out exactly; the measured gap between estimate and exact total is below 1e-12, so the margin keeps
# every candidate that could be the worst and the choice is the one the exact totals give.
def settle_braking(model, live, read, target, height_above_deck_m, surface=None):
    settled = {}
    field = BrakingField(model, surface, height_above_deck_m) if surface is not None else None
    for adverse, critical in live.items():
        candidates = [critical, *critical.alternatives]
        if field is None:
            worth_working_out = range(len(candidates))
        else:
            sign = adverse_sign(adverse)
            estimates = [sign * field.estimate(candidate, adverse == BIGGER_IS_WORSE) for candidate in candidates]
            worst_estimate = max(estimates)
            margin = ESTIMATE_MARGIN * (1.0 + abs(worst_estimate))
            worth_working_out = [k for k, estimate in enumerate(estimates) if estimate >= worst_estimate - margin]
        totals = {k: live_with_braking(model, candidates[k], read, *target, height_above_deck_m=height_above_deck_m) for k in worth_working_out}
        sign = adverse_sign(adverse)
        chosen = candidates[max(totals, key=lambda k: (sign * totals[k], -k))]  # the worst total, the earliest candidate on a tie
        if chosen is not critical:
            # the chosen alternative is shared with other places, and the search's worst lists it: copy both so neither refers back
            searched = copy.copy(critical)
            searched.alternatives = []
            chosen = copy.copy(chosen)
            chosen.searched = searched
        settled[adverse] = chosen
    return settled


# live load response plus the worse of the two braking directions
def live_with_braking(model, critical, read, girder, place, *, height_above_deck_m=None, details=None):
    if not critical.takes_braking:
        if details is not None:
            details.update(cases={}, responses={}, selected=None, live=critical.response, combined=critical.response)
        return critical.response
    cases = braking_load_cases(model, critical, height_above_deck_m=height_above_deck_m)
    responses = {name: read(case, girder, place) for name, case in cases.items()}
    choose = max if critical.adverse == BIGGER_IS_WORSE else min
    direction = choose(responses, key=lambda name: responses[name])
    combined = critical.response + responses[direction]
    if details is not None:
        details.update(cases=cases, responses=responses, selected=direction, live=critical.response, combined=combined)
    return combined


# every mix of wind sides and directions, with wind on the vehicles if asked
def wind_alternatives(wind_forces, read, girder, place, with_the_live_load):
    suffix = WITH_LIVE_LOAD if with_the_live_load else WITHOUT_LIVE_LOAD
    verticals = [f"vertical {way}, B/4 {side}" for way in ("upward", "downward") for side in ("left", "right")]
    on_the_bridge = [f"longitudinal{suffix}", *(f"transverse {side}{suffix}" for side in WIND_SIDES), *verticals]
    on_the_vehicles = ["on live load, longitudinal", *(f"on live load {side}" for side in WIND_SIDES)] if with_the_live_load else []
    response = {name: read(wind_forces[name], girder, place) for name in on_the_bridge + on_the_vehicles}
    alternatives = []
    for side, along, vertical, (across_factor, along_factor) in itertools.product(WIND_SIDES, BOTH_WAYS, verticals, wind_forces.directions):
        effect = across_factor * response[f"transverse {side}{suffix}"] + along * along_factor * response[f"longitudinal{suffix}"]
        effect += response[vertical]
        if with_the_live_load:
            effect += across_factor * response[f"on live load {side}"] + along * along_factor * response["on live load, longitudinal"]
        alternatives.append(effect)
    return alternatives


# add a number to one effect or to each of its alternatives
def add_to(effect, extra):
    if isinstance(effect, list):
        return [value + extra for value in effect]
    return effect + extra


# does this combination put wind on the vehicles: wind is active and the combination carries both live load and wind
def wind_on_the_vehicles(wind_forces, combination):
    return bool(wind_forces) and LIVE in combination.factors and WIND in combination.factors


# the effects one combination takes at one place: with live load and wind together, wind on the vehicles too
def effects_in(combination, effects, wind_on_traffic):
    in_this_combination = dict(effects)
    if wind_on_traffic is not None and LIVE in combination.factors and WIND in combination.factors:
        in_this_combination[WIND] = wind_on_traffic
    return in_this_combination


# worst combination in each limit state, both directions, at one place
def governing_by_limit_state(effects, combinations, wind_forces, read, girder, place, at_m):
    governing, by_combination = {}, {}
    wind_on_traffic = None
    for combination in combinations:
        if wind_on_traffic is None and wind_on_the_vehicles(wind_forces, combination):
            wind_on_traffic = wind_alternatives(wind_forces, read, girder, place, with_the_live_load=True)
        in_this_combination = effects_in(combination, effects, wind_on_traffic)
        for adverse in BOTH_DIRECTIONS:
            value, shares = design_value(in_this_combination, combination, adverse)
            result = GoverningValue(value, combination.name, adverse, shares, float(at_m), applied_factors(in_this_combination, combination, adverse))
            by_combination.setdefault(combination.name, {})[adverse] = result
            by_direction = governing.setdefault(combination.limit_state, {})
            best = by_direction.get(adverse)
            if best is None or adverse_sign(adverse) * value > adverse_sign(adverse) * best.value:
                by_direction[adverse] = result
    return governing, by_combination


# Fig. 16b heating and cooling primary stresses in every girder, and the bearing movement; None with no temperature input
def thermal_results(bridge, temperature):
    if temperature is None:
        return None
    profiles = temperature_difference_profiles(bridge.deck.thickness_m)
    results = {"profiles": profiles,
               "girders": {girder: {kind: primary_thermal_stresses(bridge, girder, profile) for kind, profile in profiles.items()}
                           for girder in range(bridge.girders.count)}}
    temperature_range_c = effective_temperature_range(temperature.shade_max_c, temperature.shade_min_c, temperature.snowbound)
    results["effective range c"] = temperature_range_c
    results["free bearing movement m"] = free_bearing_movement_m(bridge.span_m, temperature_range_c)
    return results
