"""An event with too few distinct moments is no memory; the length follows the moments."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np

from src.domain.memory_selection import Shot
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories.curate import curate


T0 = dt.datetime(2026, 6, 13, 10, 0, tzinfo=dt.UTC)
PROFILE = MemoriesProfileBody()


def _scene(i: int, n: int) -> np.ndarray:
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v


def _pool(scenes: int, per_scene: int) -> list[Shot]:
    """``scenes`` distinct scenes, each shot ``per_scene`` times (identical vectors)."""
    return [
        Shot(s * 100 + k, T0 + dt.timedelta(seconds=s * 600 + k), 0.5, vector=_scene(s, scenes))
        for s in range(scenes)
        for k in range(per_scene)
    ]


def test_a_burst_day_of_one_scene_is_dull_for_an_event_but_not_for_a_person() -> None:
    pool = _pool(scenes=3, per_scene=40)
    assert curate(pool, 'event', 1, PROFILE).dull
    assert not curate(pool, 'person', 1, PROFILE).dull


def test_an_event_of_eight_distinct_moments_is_a_memory_of_eight_photos() -> None:
    cut = curate(_pool(scenes=8, per_scene=5), 'event', 1, PROFILE)
    assert (cut.dull, cut.total, len(cut.moments)) == (False, 8, 8)


def test_a_rich_event_holds_the_standard_length_and_a_long_stay_more() -> None:
    pool = _pool(scenes=40, per_scene=2)
    assert curate(pool, 'event', 1, PROFILE).total == 24
    assert curate(pool, 'event', 4, PROFILE).total == 27


def test_the_weakest_photos_by_look_are_dropped_before_the_moments_are_counted() -> None:
    pool = [
        replace(s, look=i / 100) for i, s in enumerate(_pool(scenes=40, per_scene=2))
    ]  # 80 photos, 40 scenes
    cut = curate(pool, 'event', 1, PROFILE)
    assert len(cut.moments) < 40
    assert all((s.look or 0) >= 0.2 for s in cut.moments)


def test_a_month_is_cut_from_its_standout_events_and_the_best_of_the_rest() -> None:
    pool = [replace(s, quality=0.1 + s.photo_key / 10_000) for s in _pool(scenes=40, per_scene=2)]
    whole = curate(pool, 'period', 30, PROFILE)
    featured = frozenset(s.photo_key for s in pool if s.photo_key < 600)  # scenes 0 to 5
    cut = curate(pool, 'period', 30, PROFILE, featured)
    assert len(cut.moments) < len(whole.moments)
    assert {s.photo_key for s in cut.moments if s.photo_key >= 600} <= {
        s.photo_key for s in whole.moments
    }
    assert {s.photo_key // 100 for s in cut.moments} >= set(range(6))


def test_a_candidate_with_no_standout_list_is_cut_from_every_photo() -> None:
    pool = _pool(scenes=40, per_scene=2)
    assert curate(pool, 'period', 365, PROFILE, None) == curate(pool, 'period', 365, PROFILE)
