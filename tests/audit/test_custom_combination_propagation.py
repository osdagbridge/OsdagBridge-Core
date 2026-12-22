"""Issue #89: the analyzer runs every IRC:6 combination and no custom one, so the UI's selections it does not follow are refused
or stated, never silently dropped."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "integration"))
from analyzer_helper import supported_input  # noqa: E402
from test_opensees_analyzer import prepared  # noqa: E402
from osdagbridge_core.utils import common as C  # noqa: E402
from osdagbridge_core.solvers.opensees_analyzer.unsupported_inputs import (  # noqa: E402
    ACCIDENTAL_NOTE, LC_SELECTION_KEY, TEMPERATURE_NOTE, check_capability, simplifications)


def test_an_included_custom_combination_is_refused():
    b = prepared(supported_input())
    b.input_dict[C.KEY_LC_COMBINATIONS] = [{"name": "Custom ULS", "included": True, "items": [{"case": "DL", "factor": "1.5"}]}]
    with pytest.raises(ValueError, match="'Custom ULS'.*not analysed"):
        check_capability(b)


def test_an_excluded_custom_combination_runs():
    b = prepared(supported_input())
    b.input_dict[C.KEY_LC_COMBINATIONS] = [{"name": "Custom ULS", "included": False, "items": []}]
    check_capability(b)


def test_unticked_irc_combinations_are_stated_as_still_checked():
    b = prepared(supported_input())
    b.input_dict[LC_SELECTION_KEY] = [{"key": "loading.load_combination.basic.ll_leading.adding", "included": False}]
    assert any("including those unticked" in note for note in simplifications(b))


def test_accidental_and_temperature_are_always_stated():
    notes = simplifications(prepared(supported_input()))
    assert ACCIDENTAL_NOTE in notes and TEMPERATURE_NOTE in notes
