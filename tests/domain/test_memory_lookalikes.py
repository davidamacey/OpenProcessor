"""Look-alikes are thinned to one shot and the length follows the distinct moments (pure)."""

from __future__ import annotations

import datetime as dt

import numpy as np

from src.domain.memory_selection import Shot, memory_length, thin_lookalikes


T0 = dt.datetime(2026, 6, 13, 10, 0, tzinfo=dt.UTC)


def _unit(*xs: float) -> np.ndarray:
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


SCENE_A = _unit(1, 0, 0, 0)
SCENE_A2 = _unit(1, 0.3, 0, 0)  # cosine about 0.96 with A
SCENE_A3 = _unit(1, 0.9, 0, 0)  # cosine about 0.74 with A, 0.88 with A2
SCENE_B = _unit(0, 1, 0, 0)


def _shot(
    key: int, seconds: float, vector: np.ndarray | None, quality: float = 0.5, **more: object
) -> Shot:
    return Shot(key, T0 + dt.timedelta(seconds=seconds), quality, vector=vector, **more)  # type: ignore[arg-type]


def _keys(shots: list[Shot]) -> list[int]:
    return [s.photo_key for s in shots]


def test_look_alikes_leave_the_best_one() -> None:
    pool = [_shot(1, 0, SCENE_A, 0.4), _shot(2, 3, SCENE_A2, 0.9), _shot(3, 6, SCENE_A, 0.5)]
    assert _keys(thin_lookalikes(pool, 0.8)) == [2]


def test_a_favourite_beats_a_better_scored_look_alike() -> None:
    pool = [_shot(1, 0, SCENE_A, 0.4, favourite=True), _shot(2, 3, SCENE_A2, 0.9)]
    assert _keys(thin_lookalikes(pool, 0.8)) == [1]


def test_the_sharper_shot_wins_a_tie_of_quality() -> None:
    pool = [_shot(1, 0, SCENE_A, 0.5, sharpness=0.2), _shot(2, 3, SCENE_A2, 0.5, sharpness=0.9)]
    assert _keys(thin_lookalikes(pool, 0.8)) == [2]


def test_there_is_no_time_window_a_look_alike_hours_later_is_still_one() -> None:
    pool = [_shot(1, 0, SCENE_A, 0.9), _shot(2, 7200, SCENE_A2, 0.5)]
    assert _keys(thin_lookalikes(pool, 0.8)) == [1]


def test_different_scenes_all_stay() -> None:
    pool = [_shot(1, 0, SCENE_A), _shot(2, 3, SCENE_B), _shot(3, 6, _unit(0, 0, 1, 0))]
    assert _keys(thin_lookalikes(pool, 0.8)) == [1, 2, 3]


def test_no_two_kept_shots_are_at_or_above_the_cosine_even_along_a_chain() -> None:
    # A to A2 is a look-alike, A2 to A3 is, A to A3 is not: the leader pass keeps A (best) and A3
    pool = [_shot(1, 0, SCENE_A, 0.9), _shot(2, 1, SCENE_A2, 0.6), _shot(3, 2, SCENE_A3, 0.5)]
    kept = thin_lookalikes(pool, 0.8)
    assert _keys(kept) == [1, 3]
    assert float(kept[0].vector @ kept[1].vector) < 0.8  # type: ignore[operator]


def test_a_pool_without_every_vector_or_a_zero_cosine_is_left_whole() -> None:
    assert _keys(thin_lookalikes([_shot(1, 0, SCENE_A), _shot(2, 3, None)], 0.8)) == [1, 2]
    assert _keys(thin_lookalikes([_shot(1, 0, SCENE_A), _shot(2, 3, SCENE_A)], 0.0)) == [1, 2]


def test_the_answer_does_not_depend_on_the_order_of_the_pool() -> None:
    pool = [_shot(1, 0, SCENE_A, 0.4), _shot(2, 3, SCENE_A2, 0.9), _shot(3, 6, SCENE_B, 0.5)]
    assert _keys(thin_lookalikes(list(reversed(pool)), 0.8)) == _keys(thin_lookalikes(pool, 0.8))


def test_the_length_follows_the_distinct_moments_never_fills_to_the_standard() -> None:
    assert memory_length(24, 1, 30, moments=15, days=1) == 15
    assert memory_length(24, 1, 30, moments=90, days=1) == 24


def test_a_stay_of_several_days_holds_one_more_photo_a_day_up_to_the_cap() -> None:
    assert memory_length(24, 1, 30, moments=90, days=3) == 26
    assert memory_length(24, 1, 30, moments=90, days=20) == 30
    assert memory_length(24, 1, 30, moments=12, days=3) == 12
