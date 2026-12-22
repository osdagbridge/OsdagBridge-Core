"""Issue #89: every load group of a combination must be present (IRC:6 Annex B para 3(i)).

A missing or misspelt group stops the run; a load that is inactive or computes to zero is given as an explicit 0 and combines normally.
"""
import pytest

from opensees_analyzer.irc6.combinations import custom_combination, design_value, irc6_combinations
from opensees_analyzer.utils.constants import BASIC, BIGGER_IS_WORSE, DEAD, LIVE, SEISMIC, SURFACING, THERMAL, WIND

BASIC_LIVE_LEADING = next(c for c in irc6_combinations() if c.limit_state == BASIC and c.leading == LIVE)
# every group of the basic live-leading combination: wind, temperature and seismic inactive, as explicit zeros
COMPLETE = {DEAD: 100.0, SURFACING: 10.0, LIVE: [50.0, -5.0], WIND: 0.0, THERMAL: 0.0, SEISMIC: 0.0}


def test_complete_effects_match_the_hand_sum():
    # Table B.2: 1.35 DL + 1.75 DW + 1.5 LL (leading); wind and thermal accompany at 0
    assert design_value(COMPLETE, BASIC_LIVE_LEADING, BIGGER_IS_WORSE)[0] == pytest.approx(1.35 * 100 + 1.75 * 10 + 1.5 * 50)


@pytest.mark.parametrize("group", [THERMAL, WIND, LIVE])
def test_a_missing_mandatory_group_stops_the_run(group):
    effects = {k: v for k, v in COMPLETE.items() if k != group}
    with pytest.raises(ValueError, match=repr(group)):
        design_value(effects, BASIC_LIVE_LEADING, BIGGER_IS_WORSE)


def test_a_misspelt_group_stops_the_run():
    typo = custom_combination("typo", {DEAD: 1.35, "lvie": 1.5})
    with pytest.raises(ValueError, match="'lvie'"):
        design_value(COMPLETE, typo, BIGGER_IS_WORSE)


def test_a_valid_zero_response_is_kept():
    # live load that computes to exactly 0 at this place is a real, present effect
    effects = dict(COMPLETE, **{LIVE: [0.0, 0.0]})
    value, shares = design_value(effects, BASIC_LIVE_LEADING, BIGGER_IS_WORSE)
    assert value == pytest.approx(1.35 * 100 + 1.75 * 10)
    assert shares[LIVE] == 0.0
