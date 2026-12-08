"""The zero-shot look score, the floor that drops the weakest photos and the quality it joins (pure)."""

from __future__ import annotations

import datetime as dt

import numpy as np

from src.domain.memory_scoring import QualityWeights, photo_quality
from src.domain.memory_selection import Shot, drop_weak
from src.domain.photo_look import LookModel, look_model, look_scores, prompts


T0 = dt.datetime(2026, 6, 13, 10, 0, tzinfo=dt.UTC)


def _axis(i: int, n: int = 8) -> np.ndarray:
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v


def _model() -> LookModel:
    # the good prompts sit on axis 0, the bad ones on axis 1
    return look_model([_axis(0) if i % 2 == 0 else _axis(1) for i in range(len(prompts()))])


def test_a_frame_near_the_good_prompts_scores_high_and_near_the_bad_ones_low() -> None:
    scores = look_scores(np.stack([_axis(0), _axis(1), _axis(2)]), _model())
    assert scores[0] > 0.99
    assert scores[1] < 0.01
    assert abs(scores[2] - 0.5) < 1e-6  # no lean either way


def test_the_prompts_come_in_good_bad_pairs() -> None:
    assert len(prompts()) % 2 == 0
    assert prompts()[0] == 'Good photo.'
    assert prompts()[1] == 'Bad photo.'


def _shot(key: int, look: float | None, *, face: bool = False) -> Shot:
    faces = ((0.4, 0.4, 0.6, 0.6),) if face else ()
    return Shot(key, T0 + dt.timedelta(minutes=key), 0.5, faces=faces, look=look)


def test_the_lowest_share_of_a_pool_by_look_is_dropped() -> None:
    pool = [_shot(k, k / 10) for k in range(11)]
    kept = [s.photo_key for s in drop_weak(pool, 0.3, 0.15)]
    assert kept == [3, 4, 5, 6, 7, 8, 9, 10]


def test_a_photo_with_a_face_is_dropped_less_readily() -> None:
    pool = [_shot(k, k / 10, face=k in (1, 2)) for k in range(11)]
    kept = [s.photo_key for s in drop_weak(pool, 0.3, 0.15)]
    assert 2 in kept  # rank 0.2 is under the 0.3 share, but a face is dropped only under 0.15
    assert 1 not in kept
    assert 2 not in [s.photo_key for s in drop_weak(pool, 0.3, 0.3)]


def test_a_pool_without_look_scores_is_left_whole() -> None:
    assert [s.photo_key for s in drop_weak([_shot(1, None), _shot(2, None)], 0.5, 0.5)] == [1, 2]
    assert [s.photo_key for s in drop_weak([_shot(1, 0.1), _shot(2, None)], 0.5, 0.5)] == [1, 2]


def test_a_photo_with_no_look_score_is_kept_and_the_rest_are_ranked_without_it() -> None:
    pool = [_shot(1, 0.1), _shot(2, None), _shot(3, 0.9), _shot(4, 0.5)]
    assert [s.photo_key for s in drop_weak(pool, 0.3, 0.3)] == [2, 3, 4]


def test_the_look_weight_moves_the_quality_and_a_missing_look_is_neutral() -> None:
    w = QualityWeights(0.15, 0.3, 0.15, 0.1, 0.4)
    low = photo_quality(1.0, 0.0, favourite=False, picked=False, w=w, look=0.0)
    high = photo_quality(1.0, 0.0, favourite=False, picked=False, w=w, look=1.0)
    assert high - low == 0.4 / 1.1 or abs((high - low) - 0.4 / 1.1) < 1e-9
    assert photo_quality(1.0, 0.0, favourite=False, picked=False, w=w) == photo_quality(
        1.0, 0.0, favourite=False, picked=False, w=w, look=0.5
    )
    old = QualityWeights(0.45, 0.3, 0.15, 0.1)
    assert 0 <= photo_quality(0.2, 0.1, favourite=True, picked=False, w=old) <= 1
