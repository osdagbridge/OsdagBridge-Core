DIAGONALS = ("diagonal_down", "diagonal_up", "k_top_left", "k_top_right", "k_bottom_left", "k_bottom_right")
CHORDS = ("top_chord", "bottom_chord")
SMALLEST_REPORTED_KN = 0.005  # OsdagBridge reports nothing at or below 5 N
REPORTED_DECIMALS = 3


# The ultimate limit states braces are designed for, the same ones the girder demands read.
def ultimate_limit_states(engine):
    return ["ultimate, basic"] + (["ultimate, seismic"] if engine.seismic is not None else [])


# Brace stations between the two support lines.
def intermediate_stations(engine):
    return range(1, engine.bridge_input.bracing.station_count - 1)


# The two support lines, where the end diaphragms sit.
def end_stations(engine):
    return (0, engine.bridge_input.bracing.station_count - 1)


# OsdagBridge's name for the girder pair the analyzer numbers from 0 at G1-G2.
def pair_name(pair_index):
    return f"G{pair_index + 1}-G{pair_index + 2}"


# Each member's ULS values by limit state: the IRC traffic analysis, then Class SV (cl. 204.5) and the construction stage on the bare
# steel (cl. 218, Table B.2) where they were analysed.
def member_value_sets(engine):
    sets = [(engine.brace_values.members, ultimate_limit_states(engine))]
    if engine.special_vehicle is not None:
        sets.append((engine.special_vehicle.braces, ["ultimate, basic"]))
    if engine.construction is not None:
        sets.append((engine.construction.braces, ["ultimate, construction", "ultimate, seismic during construction"]))
    return sets


# Every governing ULS axial force (kN, tension positive) of these roles in one pair at these stations.
def governing_forces(engine, pair_index, stations, roles):
    return [value for members, states in member_value_sets(engine) for (pair, station, role), by_state in members.items()
            if pair == pair_index and station in stations and role in roles
            for state in states for value in by_state.get(state, {}).values()]


# Tension and compression of one member kind in OsdagBridge's keys: compression as a magnitude, None when negligible.
def tension_and_compression(prefix, forces):
    summary = dict.fromkeys((f"{prefix}_tension_kN", f"{prefix}_tension_gov_lc", f"{prefix}_compression_kN", f"{prefix}_compression_gov_lc"))
    if not forces:
        return summary
    tension = max(forces, key=lambda force: force.value)
    compression = min(forces, key=lambda force: force.value)
    if tension.value > SMALLEST_REPORTED_KN:
        summary[f"{prefix}_tension_kN"] = round(tension.value, REPORTED_DECIMALS)
        summary[f"{prefix}_tension_gov_lc"] = tension.combination
    if compression.value < -SMALLEST_REPORTED_KN:
        summary[f"{prefix}_compression_kN"] = round(abs(compression.value), REPORTED_DECIMALS)
        summary[f"{prefix}_compression_gov_lc"] = compression.combination
    return summary


# One girder pair's design forces: the analyzer's member axial forces, already along each member, never resolved again.
def pair_forces(engine, pair_index, stations):
    return {**tension_and_compression("diag", governing_forces(engine, pair_index, stations, DIAGONALS)),
            **tension_and_compression("chord", governing_forces(engine, pair_index, stations, CHORDS))}
