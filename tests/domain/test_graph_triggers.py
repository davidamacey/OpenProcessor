"""The rules behind the graph's standout terms and memory kinds (pure, no database): a first visit, a reunion, a
group at an event, an occasion
(``docs/design/photo_library/knowledge_graph_plan.md`` sections 8.1 and 8.2)."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.graph_model import HomeModel, Residence
from src.domain.graph_triggers import (
    PlaceSight,
    first_place,
    group_term,
    near_anniversary,
    occasion_term,
    reunited,
)


DAY = dt.date(2024, 5, 10)
HOME_LISBON = (38.72, -9.14)
HOME = HomeModel((Residence(HOME_LISBON, None, None),), 'Europe/Lisbon', 'PT')
TRIP_KM = 100.0


def _sight(
    kind: str,
    key: str,
    *,
    first: dt.date | None = DAY,
    centre: tuple[float, float] | None = (48.85, 2.35),
    basis: str = 'located',
    name: str | None = 'Paris',
) -> PlaceSight:
    return PlaceSight(kind, key, name, first, centre, basis)


def test_the_first_visit_to_a_country_other_than_home_is_a_full_term_and_names_the_country() -> (
    None
):
    sights = [_sight('locality', 'locality:1'), _sight('country', 'country:FR', name=None)]
    found = first_place(DAY, sights, HOME, TRIP_KM)
    assert found is not None
    assert (found.term, found.name, found.basis) == (1.0, 'France', 'located')


def test_a_country_seen_before_is_not_a_first_visit_and_neither_is_home() -> None:
    seen = [_sight('country', 'country:FR', first=DAY - dt.timedelta(days=3), name=None)]
    assert first_place(DAY, seen, HOME, TRIP_KM) is None
    home_country = [_sight('country', 'country:PT', name=None, centre=None)]
    assert first_place(DAY, home_country, HOME, TRIP_KM) is None


def test_the_first_visit_to_a_far_town_in_the_home_country_is_a_lower_term() -> None:
    far = _sight('locality', 'locality:2', centre=(41.15, -8.61), name='Porto')
    found = first_place(DAY, [far], HOME, TRIP_KM)
    assert found is not None
    assert (found.term, found.name) == (0.6, 'Porto')


def test_a_town_near_home_is_no_first_visit() -> None:
    near = _sight('locality', 'locality:3', centre=(38.8, -9.2), name='Sintra')
    assert first_place(DAY, [near], HOME, TRIP_KM) is None


def test_no_home_means_no_claim_of_a_first_visit() -> None:
    assert first_place(DAY, [_sight('country', 'country:FR', name=None)], None, TRIP_KM) is None
    no_country = HomeModel((Residence(HOME_LISBON, None, None),), None, None)
    only_towns = [_sight('locality', 'locality:2', centre=(41.15, -8.61))]
    assert first_place(DAY, only_towns, no_country, TRIP_KM) is not None
    assert (
        first_place(DAY, [_sight('country', 'country:FR', name=None)], no_country, TRIP_KM) is None
    )


def test_a_position_known_only_by_the_clock_is_no_first_visit() -> None:
    sights = [_sight('country', 'country:FR', name=None, basis='timezone')]
    assert first_place(DAY, sights, HOME, TRIP_KM) is None


def test_an_estimated_position_counts_and_keeps_its_basis() -> None:
    sights = [_sight('country', 'country:FR', name=None, basis='estimated')]
    found = first_place(DAY, sights, HOME, TRIP_KM)
    assert found is not None
    assert found.basis == 'estimated'


@pytest.mark.parametrize(
    ('gap', 'median', 'floor', 'expected'),
    [
        (400, None, 365, True),
        (364, None, 365, False),
        (400, 150.0, 365, False),  # three times the usual gap is 450 days
        (460, 150.0, 365, True),
        (400, 30.0, 365, True),  # the floor decides when the usual gap is short
    ],
)
def test_a_reunion_needs_the_longer_of_the_floor_and_three_usual_gaps(
    gap: int, median: float | None, floor: int, expected: bool
) -> None:
    assert reunited(gap, median, floor) is expected


@pytest.mark.parametrize(
    ('weight', 'members', 'expected'),
    [(1.0, 3, 1.0), (1.0, 6, 1.0), (0.5, 4, 2 / 3), (0.25, 4, 1 / 3), (0.0, 4, 0.0)],
)
def test_the_group_term_is_the_members_present_over_three_at_most_one(
    weight: float, members: int, expected: float
) -> None:
    assert group_term(weight, members) == pytest.approx(expected)


def test_the_occasion_term_is_one_for_the_day_and_half_for_an_eve() -> None:
    assert occasion_term([('celebrates', 1.0)]) == 1.0
    assert occasion_term([('celebrates', 0.5)]) == 0.5
    assert occasion_term([('celebrates', 0.5), ('birthday_of', 1.0)]) == 1.0
    assert occasion_term([]) == 0.0


@pytest.mark.parametrize(
    ('last', 'today', 'expected'),
    [
        (dt.date(2023, 6, 10), dt.date(2025, 6, 14), True),
        (dt.date(2023, 6, 10), dt.date(2025, 6, 18), False),  # eight days past
        (dt.date(2023, 6, 10), dt.date(2025, 6, 3), True),  # seven days before
        (dt.date(2023, 12, 30), dt.date(2025, 1, 2), True),  # across the new year
        (dt.date(2024, 2, 29), dt.date(2025, 3, 2), True),  # a leap day keeps its place
    ],
)
def test_today_is_near_the_anniversary_of_the_last_event(
    last: dt.date, today: dt.date, expected: bool
) -> None:
    assert near_anniversary(last, today, 7) is expected
