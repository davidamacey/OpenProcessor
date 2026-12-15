"""Look-alikes are thinned to one shot and the length follows the distinct moments (pure)."""

from __future__ import annotations

import datetime as dt
import itertools
from typing import Any

import numpy as np
import pytest

from src.domain.memory_selection import (
    LookalikeCutMissingError,
    Shot,
    lookalike_cosine,
    memory_length,
    thin_lookalikes,
)


T0 = dt.datetime(2026, 6, 13, 10, 0, tzinfo=dt.UTC)


def _unit(*xs: float) -> np.ndarray:
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


SCENE_A = _unit(1, 0, 0, 0)
SCENE_A2 = _unit(1, 0.3, 0, 0)  # cosine about 0.96 with A
SCENE_A3 = _unit(1, 0.9, 0, 0)  # cosine about 0.74 with A, 0.88 with A2
SCENE_B = _unit(0, 1, 0, 0)


def _shot(
    key: int, seconds: float, vector: np.ndarray | None, quality: float = 0.5, **more: Any
) -> Shot:
    return Shot(key, T0 + dt.timedelta(seconds=seconds), quality, vector=vector, **more)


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
    v0, v1 = kept[0].vector, kept[1].vector
    assert v0 is not None
    assert v1 is not None
    assert float(v0 @ v1) < 0.8


def test_a_zero_cosine_and_no_burst_rule_leave_the_pool_whole() -> None:
    assert _keys(thin_lookalikes([_shot(1, 0, SCENE_A), _shot(2, 3, SCENE_A)], 0.0)) == [1, 2]


def test_a_shot_with_no_vector_is_judged_by_the_clock_alone() -> None:
    far = [_shot(1, 0, SCENE_A), _shot(2, 600, None)]
    assert _keys(thin_lookalikes(far, 0.8, 10.0)) == [1, 2]
    near = [_shot(1, 0, SCENE_A, 0.9), _shot(2, 4, None, 0.5)]
    assert _keys(thin_lookalikes(near, 0.8, 10.0)) == [1]


def test_a_burst_is_one_moment_whatever_its_frames_look_like() -> None:
    pool = [
        _shot(1, 0, SCENE_A, 0.4),
        _shot(2, 6, SCENE_B, 0.9),
        _shot(3, 9, _unit(0, 0, 1, 0), 0.5),
    ]
    assert _keys(thin_lookalikes(pool, 0.8, 10.0)) == [2]
    assert _keys(thin_lookalikes(pool, 0.8)) == [1, 2, 3]


def test_no_two_kept_shots_are_within_the_burst_seconds() -> None:
    pool = [
        _shot(i, i * 4, _unit(*[1.0 if j == i % 4 else 0.0 for j in range(4)])) for i in range(30)
    ]
    kept = thin_lookalikes(pool, 0.0, 10.0)
    times = [s.taken for s in kept]
    assert all((b - a).total_seconds() > 10 for a, b in itertools.pairwise(times))
    assert len(kept) > 1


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


PE = 'pe_core_l14_336_v1'
MOBILECLIP = 'mobileclip2_s2_v2'


def test_the_cut_is_the_measured_one_of_the_frame_space() -> None:
    assert lookalike_cosine(PE, None) == 0.72
    assert lookalike_cosine(MOBILECLIP, None) == 0.765


def test_a_cut_the_user_set_wins_over_the_measured_one() -> None:
    assert lookalike_cosine(PE, 0.9) == 0.9
    assert lookalike_cosine('a_space_nobody_measured', 0.9) == 0.9


def test_a_library_with_no_frame_space_has_no_cosine_to_cut_by() -> None:
    assert lookalike_cosine(None, None) == 0.0


def test_a_frame_space_nobody_measured_refuses() -> None:
    with pytest.raises(LookalikeCutMissingError):
        lookalike_cosine('a_space_nobody_measured', None)


def test_two_photos_of_one_place_at_a_cosine_of_0_75_are_look_alikes_in_the_pe_space() -> None:
    near = _unit(0.75, 0.6614378, 0, 0)  # cosine 0.75 with SCENE_A
    pool = [_shot(1, 0, SCENE_A, 0.9), _shot(2, 3600, near, 0.5)]
    assert _keys(thin_lookalikes(pool, lookalike_cosine(PE, None))) == [1]
    assert _keys(thin_lookalikes(pool, lookalike_cosine(MOBILECLIP, None))) == [1, 2]
