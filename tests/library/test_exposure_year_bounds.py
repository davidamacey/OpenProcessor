"""The per-year ranges of the unseen-candidates read (pure; the plan is ``tests/db/test_exposure_plans.py``)."""

from __future__ import annotations

import datetime as dt

from src.db.repos.photo_exposure import year_bounds


_t = dt.datetime.fromisoformat


def test_each_year_is_a_half_open_range_newest_year_first() -> None:
    before = _t('2025-01-01T00:00')
    assert year_bounds(before, 3) == [
        (_t('2025-01-01T00:00'), _t('2025-01-01T00:00')),
        (_t('2024-01-01T00:00'), _t('2025-01-01T00:00')),
        (_t('2023-01-01T00:00'), _t('2024-01-01T00:00')),
    ]


def test_the_year_of_before_is_cut_at_before_mid_year() -> None:
    before = _t('2025-06-15T12:30')
    assert year_bounds(before, 2) == [
        (_t('2025-01-01T00:00'), before),
        (_t('2024-01-01T00:00'), _t('2025-01-01T00:00')),
    ]


def test_the_look_back_stops_at_year_one() -> None:
    bounds = year_bounds(_t('0002-03-04T00:00'), 5)
    assert [lo.year for lo, _ in bounds] == [2, 1]
