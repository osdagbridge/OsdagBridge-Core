"""Issue #89: IRC:6 Annex B has no negative factor, so a custom combination with one is refused; zero and positive factors are
hand-checked in both adverse directions."""
import math

import pytest

from opensees_analyzer.irc6.combinations import custom_combination, design_value
from opensees_analyzer.utils.constants import BIGGER_IS_WORSE, LIVE, SMALLER_IS_WORSE

ALTERNATIVES = {LIVE: [-100.0, 80.0]}


@pytest.mark.parametrize("factor", [-1.0, -0.01, math.nan, math.inf, "1.5", True])
def test_unsupported_factors_are_refused(factor):
    with pytest.raises(ValueError, match="no negative partial safety factor"):
        custom_combination("signed", {LIVE: factor})


@pytest.mark.parametrize("factor,largest,smallest", [(1.5, 120.0, -150.0), (1.0, 80.0, -100.0), (0.0, 0.0, 0.0)])
def test_supported_factors_match_the_direct_calculation(factor, largest, smallest):
    combination = custom_combination("signed", {LIVE: factor})
    # direct: factor every alternative, then take the extreme
    assert max(factor * a for a in ALTERNATIVES[LIVE]) == pytest.approx(largest)
    assert design_value(ALTERNATIVES, combination, BIGGER_IS_WORSE)[0] == pytest.approx(largest)
    assert design_value(ALTERNATIVES, combination, SMALLER_IS_WORSE)[0] == pytest.approx(smallest)
