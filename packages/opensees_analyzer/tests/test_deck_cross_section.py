"""Reading a deck across its width."""


import pytest

from opensees_analyzer.models.deck import DeckCrossSection
from opensees_analyzer.errors import CrossSectionError


def test_strips_are_laid_out_from_the_left_edge(cross_section):
    first, second = cross_section.strips[0], cross_section.strips[1]

    assert first.z_from_m == 0.0
    assert first.z_to_m == pytest.approx(1.50)
    assert second.z_from_m == pytest.approx(1.50)


def test_a_median_splits_the_traffic_in_two(cross_section):
    carriageways = cross_section.carriageways()

    assert len(carriageways) == 2
    assert carriageways[0].width_m() == pytest.approx(4.50)
    assert carriageways[1].left_m > carriageways[0].right_m


def test_footways_are_found_by_name(cross_section):
    assert [strip.name for strip in cross_section.footways()] == [
        "footpath_left",
        "footpath_right",
    ]


def test_total_width_is_every_strip_added_up(cross_section):
    assert cross_section.total_width_m() == pytest.approx(13.50)


def test_a_deck_with_nowhere_to_drive_is_refused():
    with pytest.raises(CrossSectionError, match="no carriageway"):
        DeckCrossSection.from_widths({"footpath_left": 1.5, "footpath_right": 1.5})


def test_a_negative_width_is_refused():
    with pytest.raises(CrossSectionError, match="negative"):
        DeckCrossSection.from_widths({"carriageway": 7.5, "kerb": -0.5})
