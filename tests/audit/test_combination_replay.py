"""Issue #89: results are filed, reported and replayed by combination name, so names must be unique."""
import pytest

from opensees_analyzer.irc6.combinations import check_unique_names, custom_combination, design_value, irc6_combinations
from opensees_analyzer.utils.constants import BIGGER_IS_WORSE, DEAD, LIVE


def test_duplicate_custom_names_are_refused():
    first = custom_combination("Custom ULS", {DEAD: 1.35, LIVE: 1.5})
    second = custom_combination("Custom ULS", {DEAD: 1.0, LIVE: 1.2})
    with pytest.raises(ValueError, match="'Custom ULS'"):
        check_unique_names(irc6_combinations() + [first, second])


def test_a_custom_name_may_not_reuse_an_irc_name():
    irc = irc6_combinations()
    with pytest.raises(ValueError, match="more than one"):
        check_unique_names(irc + [custom_combination(irc[0].name, {DEAD: 1.0})])


def test_unique_names_each_keep_their_own_factors():
    first = custom_combination("Custom ULS 1", {DEAD: 1.35, LIVE: 1.5})
    second = custom_combination("Custom ULS 2", {DEAD: 1.0, LIVE: 1.2})
    check_unique_names(irc6_combinations() + [first, second])
    effects = {DEAD: 100.0, LIVE: [50.0]}
    assert design_value(effects, first, BIGGER_IS_WORSE)[0] == pytest.approx(1.35 * 100 + 1.5 * 50)
    assert design_value(effects, second, BIGGER_IS_WORSE)[0] == pytest.approx(1.0 * 100 + 1.2 * 50)


def test_the_irc_combinations_are_uniquely_named():
    check_unique_names(irc6_combinations())
    check_unique_names(irc6_combinations(wind_speed_at_deck_mps=40.0))
