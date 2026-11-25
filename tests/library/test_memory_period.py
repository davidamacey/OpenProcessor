"""The memory kind ``period``: full months and years with enough eligible photos, newest first, capped."""

from __future__ import annotations

import datetime as dt

from src.services.library.memories.periods import Period, full_periods, to_offer


FIRST = dt.date(2022, 3, 17)
TODAY = dt.date(2025, 6, 10)


def found(counts: dict[tuple[int, int], int]) -> list[Period]:
    return full_periods(counts, FIRST, TODAY, min_month=80, min_year=300)


def test_a_month_under_the_minimum_is_not_offered_and_a_full_one_over_it_is() -> None:
    assert found({(2023, 5): 79}) == []
    assert found({(2023, 5): 80}) == [
        Period('month', dt.date(2023, 5, 1), dt.date(2023, 5, 31), 80)
    ]


def test_a_half_month_is_not_a_period() -> None:
    assert found({(2022, 3): 500}) == []
    assert found({(2025, 6): 500}) == []
    assert [p.start for p in found({(2022, 4): 90})] == [dt.date(2022, 4, 1)]


def test_a_year_needs_its_own_minimum_and_a_full_span() -> None:
    months = {(2023, m): 30 for m in range(1, 11)}
    years = [p for p in found(months) if p.unit == 'year']
    assert [(p.start.year, p.n) for p in years] == [(2023, 300)]
    assert [p for p in found({(2022, m): 40 for m in range(3, 13)}) if p.unit == 'year'] == []
    assert [p for p in found({(2025, m): 100 for m in range(1, 6)}) if p.unit == 'year'] == []


def test_the_newest_come_first() -> None:
    order = [p.start for p in found({(2023, 1): 90, (2024, 9): 90, (2023, 12): 90})]
    assert order == [dt.date(2024, 9, 1), dt.date(2023, 12, 1), dt.date(2023, 1, 1)]


def test_at_most_the_cap_are_suggested_at_once_and_a_made_one_never_returns() -> None:
    every = found({(2023, m): 90 for m in range(1, 13)})
    assert len(to_offer(every, [], max_suggested=12, n_suggested=0)) == 12
    assert len(to_offer(every, [], max_suggested=12, n_suggested=9)) == 3
    assert to_offer(every, [], max_suggested=12, n_suggested=12) == []
    made = [(every[0].start, every[0].end)]
    again = to_offer(every, made, max_suggested=12, n_suggested=0)
    assert every[0] not in again
    assert len(again) == len(every) - 1
