from opensees_analyzer.irc6.impact import impact_factor
from opensees_analyzer.irc6.irc_constants import FATIGUE_TRUCK_AXLE_LOADS_KN, SPECIAL_VEHICLE_AXLE_LOADS_KN
from opensees_analyzer.irc6.fatigue import fatigue_impact_factor
from opensees_analyzer.irc6.vehicles import CLASS_70R_TRACKED, CLASS_70R_WHEELED, CLASS_A
from opensees_analyzer.utils.constants import BASIC, BIGGER_IS_WORSE, MAX_MOMENT
from osdagbridge_core.utils import common as C

IMPACT_DECIMALS = 3
LOAD_DECIMALS = 2


# A vehicle's weight in kN (the analyzer holds IRC loads in kN as Amendment 10 prints them), rounded as the live-load report prints it.
def total_load_kn(load_kn):
    return round(load_kn, LOAD_DECIMALS)


# The report's live-load table from the analyzer's IRC vehicles and impact factors (cl. 208): Class A, 70R wheeled (the report's shared AA/70R
# row) and 70R tracked each get their own, the fatigue truck half the Class A impact (cl. 204.6). Class SV takes no impact (cl. 204.5.4).
def live_load_report_values(span_m):
    return {
        C.KEY_LL_IMPACT_FACTOR_CLASS_A: round(impact_factor(CLASS_A.name, span_m), IMPACT_DECIMALS),
        C.KEY_LL_IMPACT_FACTOR_CLASS_AA_70R: round(impact_factor(CLASS_70R_WHEELED.name, span_m), IMPACT_DECIMALS),
        C.KEY_LL_IMPACT_FACTOR_70R_TRACKED: round(impact_factor(CLASS_70R_TRACKED.name, span_m), IMPACT_DECIMALS),
        C.KEY_LL_IMPACT_FACTOR_FATIGUE: round(fatigue_impact_factor(span_m), IMPACT_DECIMALS),
        C.KEY_LL_VEHICLE_TOTAL_LOAD_CLASS_A: total_load_kn(CLASS_A.total_load_kn()),
        C.KEY_LL_VEHICLE_TOTAL_LOAD_70R_WHEELED: total_load_kn(CLASS_70R_WHEELED.total_load_kn()),
        C.KEY_LL_VEHICLE_TOTAL_LOAD_70R_TRACKED: total_load_kn(CLASS_70R_TRACKED.total_load_kn()),
        C.KEY_LL_VEHICLE_TOTAL_LOAD_FATIGUE: total_load_kn(sum(FATIGUE_TRUCK_AXLE_LOADS_KN)),
        C.KEY_LL_VEHICLE_TOTAL_LOAD_CLASS_SV: total_load_kn(sum(SPECIAL_VEHICLE_AXLE_LOADS_KN)),
    }


# the report's vehicle type names for the braking column
BRAKING_TYPES = {CLASS_A.name: "ClassA", CLASS_70R_WHEELED.name: "Class70R", CLASS_70R_TRACKED.name: "Class70RT"}


# a live load arrangement by its vehicles, e.g. "Class A + Class 70R Wheeled"
def case_name(critical):
    return " + ".join(placed.vehicle_name.replace("_", " ") for placed in critical.vehicles) or "Footway and crowd only"


# governing live load case (ULS maximum moment), every arrangement found with its lane reduction, and the vehicles braked in the governing one
def live_load_cases(values):
    girder, _ = values.governing(MAX_MOMENT, BASIC, BIGGER_IS_WORSE)
    governing = values.criticals[girder, MAX_MOMENT, BIGGER_IS_WORSE]
    considered = list(dict.fromkeys((case_name(c), round(float(c.lane_reduction), 2)) for c in values.criticals.values()))
    braked = sorted({BRAKING_TYPES[v.vehicle_name] for v in governing.vehicles if v.vehicle_name in BRAKING_TYPES}) if governing.takes_braking else []
    return {C.KEY_LL_GOVERNING_CASE: case_name(governing), C.KEY_LL_CASES_CONSIDERED: considered, C.KEY_LL_BRAKING_VEHICLES: braked}
