"""A month is chosen from the photos of its standout events plus the best of the rest (pure)."""

from __future__ import annotations

import datetime as dt

from src.domain.memory_selection import Shot, standout_pool


T0 = dt.datetime(2026, 6, 1, 10, 0, tzinfo=dt.UTC)


def _shots(n: int, *, first_key: int = 0) -> list[Shot]:
    """``n`` shots, the later ones better (quality rises with the key)."""
    return [
        Shot(first_key + i, T0 + dt.timedelta(hours=i), quality=(i + 1) / (n + 1)) for i in range(n)
    ]


def test_every_photo_of_a_standout_event_stays_and_the_best_of_the_rest_join_it() -> None:
    pool = _shots(20)
    featured = frozenset({0, 1, 2})
    kept = {s.photo_key for s in standout_pool(pool, featured, 0.25)}
    assert kept == {
        0,
        1,
        2,
        15,
        16,
        17,
        18,
        19,
    }  # 17 others: a quarter, rounded up, is the best five


def test_a_share_of_zero_leaves_only_the_standout_events() -> None:
    kept = {s.photo_key for s in standout_pool(_shots(10), frozenset({3, 4}), 0.0)}
    assert kept == {3, 4}


def test_a_month_with_no_standout_event_is_its_best_photos() -> None:
    kept = {s.photo_key for s in standout_pool(_shots(20), frozenset(), 0.25)}
    assert kept == {15, 16, 17, 18, 19}


def test_a_featured_key_outside_the_pool_is_ignored_and_the_time_order_is_kept() -> None:
    out = standout_pool(_shots(8), frozenset({99, 0}), 0.5)
    assert [s.photo_key for s in out] == sorted(s.photo_key for s in out)
    assert 99 not in {s.photo_key for s in out}
    assert 0 in {s.photo_key for s in out}


def test_a_share_rounds_up_so_a_small_rest_keeps_a_photo() -> None:
    kept = {s.photo_key for s in standout_pool(_shots(4), frozenset({0}), 0.2)}
    assert kept == {0, 3}
