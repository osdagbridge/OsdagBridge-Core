import math

from opensees_analyzer.helpers import adverse_sign
from opensees_analyzer.irc6.irc_constants import (
    EACH_VARIABLE_LOAD_LEADS_IN,
    LIVE_LOAD_OFF_ABOVE_WIND_SPEED_MPS,
    PERMANENT_LOAD_FACTORS,
    VARIABLE_LOAD_FACTORS,
)
from opensees_analyzer.utils.constants import LIVE, WIND

IGNORED_WHEN_RELIEVING = 0.0


class Combination:
    # one Annex B combination: its limit state and a factor pair per load group
    def __init__(self, name, limit_state, factors, leading=None):
        self.name = name
        self.limit_state = limit_state
        self.factors = factors
        self.leading = leading

# every Annex B combination, one variable load leading at a time
def irc6_combinations(wind_speed_at_deck_mps=None):
    combinations = []
    for limit_state, variable_loads in VARIABLE_LOAD_FACTORS.items():
        if limit_state in EACH_VARIABLE_LOAD_LEADS_IN:
            leaders = list(variable_loads)
        else:
            leaders = [group for group, (leading, _) in variable_loads.items() if leading is not None] or [None]
        for leading in leaders:
            factors = dict(PERMANENT_LOAD_FACTORS[limit_state])
            for group, (leading_factor, accompanying_factor) in variable_loads.items():
                factor = leading_factor if group == leading else accompanying_factor
                factors[group] = (factor, IGNORED_WHEN_RELIEVING)
            if too_windy_for_traffic(wind_speed_at_deck_mps) and LIVE in factors and WIND in factors:
                del factors[LIVE if leading == WIND else WIND]
            name = limit_state if leading is None else f"{limit_state}, {leading} leading"
            combinations.append(Combination(name, limit_state, factors, leading))
    return combinations


# over 36 m/s at deck level no live load goes with wind
def too_windy_for_traffic(wind_speed_at_deck_mps):
    return wind_speed_at_deck_mps is not None and wind_speed_at_deck_mps > LIVE_LOAD_OFF_ABOVE_WIND_SPEED_MPS


# a user combination: same factor whether it adds or relieves. No Annex B table has a negative factor, so none is taken.
def custom_combination(name, factors, limit_state="custom"):
    for group, factor in factors.items():
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor < 0:
            raise ValueError(f"custom combination {name!r}: the factor on {group!r} is {factor!r}; it must be a number of 0 or more "
                             f"(IRC:6 Annex B has no negative partial safety factor)")
    return Combination(name, limit_state, {group: (factor, factor) for group, factor in factors.items()})


# factored sum for one combination, each group taking its adding or relieving factor
def design_value(effects, combination, adverse):
    check_every_group_present(effects, combination)
    worse_is_positive = adverse_sign(adverse)
    shares = {}
    for group, (adding, relieving) in combination.factors.items():
        effect = worst_of(effects[group], worse_is_positive)
        factor = adding if worse_is_positive * effect >= 0 else relieving
        shares[group] = factor * effect
    return (sum(shares.values()), shares)


# the factor design_value applies to each group: adding where its effect makes the value worse, relieving where it eases it
def applied_factors(effects, combination, adverse):
    worse_is_positive = adverse_sign(adverse)
    return {group: adding if worse_is_positive * worst_of(effects[group], worse_is_positive) >= 0 else relieving
            for group, (adding, relieving) in combination.factors.items()}


# Annex B para 3(i): every load of the combination is combined. A load with no effect here must be given as 0; a group with no
# effect at all (missing, or a misspelt name) stops the run rather than counting as 0.
def check_every_group_present(effects, combination):
    missing = [group for group in combination.factors if group not in effects]
    if missing:
        raise ValueError(f"combination {combination.name!r}: no effect for {', '.join(map(repr, missing))}; "
                         f"the loads analysed are {', '.join(map(repr, effects))}")


# names must be unique: results are filed, reported and replayed by combination name
def check_unique_names(combinations):
    names = [combination.name for combination in combinations]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"more than one load combination is named {', '.join(map(repr, repeated))}; give each a different name")


# worst of a group's alternatives in this direction
def worst_of(effect, worse_is_positive):
    alternatives = effect if isinstance(effect, (list, tuple)) else [effect]
    return max(alternatives, key=lambda value: worse_is_positive * value)
