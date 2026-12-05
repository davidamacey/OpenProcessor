"""The occasion rules of the knowledge graph (``docs/design/photo_library/knowledge_graph_plan.md`` 7.7): a holiday's
key, the weight of an event on a holiday, and whether an event is a person's birthday."""

from __future__ import annotations

import datetime as dt

from src.domain import graph_occasions as occ
from src.domain.holidays import holidays_in


def _d(year: int, month: int, day: int) -> dt.date:
    return dt.date(year, month, day)


def test_a_holiday_key_is_the_country_the_subdivision_and_the_folded_name() -> None:
    assert occ.holiday_key('PT', None, 'Freedom Day') == 'holiday:PT:freedom day'
    assert occ.holiday_key('DE', 'BY', 'Christmas Day') == 'holiday:DE-BY:christmas day'


def test_a_holiday_key_is_the_same_in_every_year() -> None:
    # The key carries no year: the holiday of 2025 and the holiday of 2026 are one entity.
    in_2025 = {
        d.name: occ.holiday_key('PT', None, d.name) for d in holidays_in('PT', None, 2025, 2025)
    }
    in_2026 = {
        d.name: occ.holiday_key('PT', None, d.name) for d in holidays_in('PT', None, 2026, 2026)
    }
    assert in_2025['Christmas Day'] == in_2026['Christmas Day'] == 'holiday:PT:christmas day'
    assert set(in_2025.values()) == set(in_2026.values())


def test_a_holiday_key_folds_case_and_white_space() -> None:
    assert occ.holiday_key('PT', None, '  freedom   DAY ') == occ.holiday_key(
        'PT', None, 'Freedom Day'
    )


def test_an_event_on_a_holiday_counts_one() -> None:
    assert occ.celebrates_weight(_d(2026, 4, 25), _d(2026, 4, 25), _d(2026, 4, 25)) == 1.0


def test_an_event_spanning_a_holiday_counts_one() -> None:
    assert occ.celebrates_weight(_d(2026, 4, 24), _d(2026, 4, 27), _d(2026, 4, 25)) == 1.0


def test_an_eve_counts_half() -> None:
    # The event ends on the day before the holiday: the eve.
    assert occ.celebrates_weight(_d(2026, 4, 24), _d(2026, 4, 24), _d(2026, 4, 25)) == 0.5


def test_the_day_after_a_holiday_also_counts_half() -> None:
    assert occ.celebrates_weight(_d(2026, 4, 26), _d(2026, 4, 26), _d(2026, 4, 25)) == 0.5


def test_an_event_two_days_from_a_holiday_does_not_celebrate_it() -> None:
    assert occ.celebrates_weight(_d(2026, 4, 23), _d(2026, 4, 23), _d(2026, 4, 25)) == 0.0


def test_an_event_on_a_birthday_is_the_birthday() -> None:
    assert occ.is_birthday(_d(2026, 6, 3), _d(2026, 6, 3), birth_month=6, birth_day=3)


def test_an_event_a_day_either_side_of_a_birthday_is_the_birthday() -> None:
    assert occ.is_birthday(_d(2026, 6, 4), _d(2026, 6, 4), birth_month=6, birth_day=3)
    assert occ.is_birthday(_d(2026, 6, 2), _d(2026, 6, 2), birth_month=6, birth_day=3)


def test_an_event_two_days_from_a_birthday_is_not_the_birthday() -> None:
    assert not occ.is_birthday(_d(2026, 6, 5), _d(2026, 6, 5), birth_month=6, birth_day=3)


def test_a_span_that_crosses_new_year_matches_a_birthday_on_31_december() -> None:
    assert occ.is_birthday(_d(2026, 1, 1), _d(2026, 1, 2), birth_month=12, birth_day=31)


def test_a_birthday_on_29_february_is_kept_on_28_february_in_a_common_year() -> None:
    assert occ.is_birthday(_d(2026, 2, 28), _d(2026, 2, 28), birth_month=2, birth_day=29)
    assert occ.is_birthday(_d(2028, 2, 29), _d(2028, 2, 29), birth_month=2, birth_day=29)
