"""A memory with too few distinct moments is no memory, whatever its kind; the length follows the moments."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np

from src.domain.memory_selection import Shot
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories.curate import curate


T0 = dt.datetime(2026, 6, 13, 10, 0, tzinfo=dt.UTC)
PROFILE = MemoriesProfileBody()
PE = 'pe_core_l14_336_v1'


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


def test_an_event_of_eight_distinct_moments_is_a_memory_of_eight_photos() -> None:
    cut = curate(_pool(scenes=8, per_scene=5), 1, PROFILE, frame_space=PE)
    assert (cut.dull, cut.total, len(cut.moments)) == (False, 8, 8)


def test_a_rich_event_holds_the_standard_length_and_a_long_stay_more() -> None:
    pool = _pool(scenes=40, per_scene=2)
    assert curate(pool, 1, PROFILE, frame_space=PE).total == 24
    assert curate(pool, 4, PROFILE, frame_space=PE).total == 27


def test_the_weakest_photos_by_look_are_dropped_before_the_moments_are_counted() -> None:
    pool = [
        replace(s, look=i / 100) for i, s in enumerate(_pool(scenes=40, per_scene=2))
    ]  # 80 photos, 40 scenes
    cut = curate(pool, 1, PROFILE, frame_space=PE)
    assert len(cut.moments) < 40
    assert all((s.look or 0) >= 0.2 for s in cut.moments)


def test_a_month_is_cut_from_its_standout_events_and_the_best_of_the_rest() -> None:
    pool = [replace(s, quality=0.1 + s.photo_key / 10_000) for s in _pool(scenes=40, per_scene=2)]
    whole = curate(pool, 30, PROFILE, frame_space=PE)
    featured = frozenset(s.photo_key for s in pool if s.photo_key < 600)  # scenes 0 to 5
    cut = curate(pool, 30, PROFILE, featured, frame_space=PE)
    assert len(cut.moments) < len(whole.moments)
    assert {s.photo_key for s in cut.moments if s.photo_key >= 600} <= {
        s.photo_key for s in whole.moments
    }
    assert {s.photo_key // 100 for s in cut.moments} >= set(range(6))


def test_a_candidate_with_no_standout_list_is_cut_from_every_photo() -> None:
    pool = _pool(scenes=40, per_scene=2)
    assert curate(pool, 365, PROFILE, None, frame_space=PE) == curate(
        pool, 365, PROFILE, frame_space=PE
    )


def test_a_burst_day_of_one_scene_is_dull_whatever_the_kind_of_memory() -> None:
    pool = _pool(scenes=3, per_scene=40)
    assert curate(pool, 1, PROFILE, frame_space=PE).dull


def test_shots_a_second_apart_are_one_moment_even_when_their_frames_differ() -> None:
    pool = [
        Shot(i, T0 + dt.timedelta(seconds=i * 5), 0.5, vector=_scene(i, 40)) for i in range(40)
    ]  # 40 different scenes, 5 s apart: one burst after another
    cut = curate(pool, 1, PROFILE, frame_space=PE)
    assert 8 <= len(cut.moments) < 40
    gaps = [
        (b.taken - a.taken).total_seconds()
        for a, b in zip(cut.moments, cut.moments[1:], strict=False)
    ]
    assert min(gaps) > PROFILE.selection.burst_seconds


def test_a_few_photos_with_no_frame_vector_do_not_switch_the_thinning_off() -> None:
    pool = [*_pool(scenes=10, per_scene=6), Shot(9000, T0 + dt.timedelta(hours=5), 0.9)]
    cut = curate(pool, 1, PROFILE, frame_space=PE)
    assert (cut.unembedded, len(cut.moments)) == (
        1,
        11,
    )  # ten scenes and the photo nothing compares


def test_a_few_photos_with_no_look_score_do_not_switch_the_floor_off() -> None:
    pool = [replace(s, look=i / 100) for i, s in enumerate(_pool(scenes=40, per_scene=2))]
    pool[0] = replace(pool[0], look=None)
    assert len(curate(pool, 1, PROFILE, frame_space=PE).moments) < 40


def test_a_single_routine_day_needs_the_moments_of_a_full_memory() -> None:
    pool = _pool(scenes=20, per_scene=3)
    assert curate(pool, 1, PROFILE, frame_space=PE).dull is False
    assert curate(pool, 1, PROFILE, routine=True, frame_space=PE).dull
    assert not curate(_pool(scenes=24, per_scene=3), 1, PROFILE, routine=True, frame_space=PE).dull


def test_a_routine_stay_of_several_days_needs_only_the_event_floor() -> None:
    assert not curate(_pool(scenes=20, per_scene=3), 3, PROFILE, routine=True, frame_space=PE).dull


def test_a_pool_with_no_photo_that_can_cover_it_is_dull() -> None:
    hazy = [replace(s, look=0.1 + i / 100) for i, s in enumerate(_pool(scenes=12, per_scene=1))]
    assert curate(hazy, 1, PROFILE, frame_space=PE).dull
    faced = [*hazy[:-1], replace(hazy[-1], faces=((0.3, 0.3, 0.6, 0.6),))]
    assert not curate(faced, 1, PROFILE, frame_space=PE).dull


def test_a_pair_at_a_cosine_of_0_75_is_one_moment_in_the_pe_space() -> None:
    near = np.array([0.75, 0.6614378, 0.0], dtype=np.float32)
    far = _scene(2, 3)
    pool = [
        Shot(1, T0, 0.9, vector=_scene(0, 3)),
        Shot(2, T0 + dt.timedelta(hours=1), 0.5, vector=near),
        Shot(3, T0 + dt.timedelta(hours=2), 0.5, vector=far),
    ]
    assert [s.photo_key for s in curate(pool, 1, PROFILE, frame_space=PE).moments] == [1, 3]


def test_a_cut_set_in_the_profile_wins_over_the_frame_space_default() -> None:
    near = np.array([0.75, 0.6614378], dtype=np.float32)
    pool = [
        Shot(1, T0, 0.9, vector=_scene(0, 2)),
        Shot(2, T0 + dt.timedelta(hours=1), 0.5, vector=near),
    ]
    loose = PROFILE.model_copy(
        update={'selection': PROFILE.selection.model_copy(update={'lookalike_cosine': 0.8})}
    )
    assert len(curate(pool, 1, loose, frame_space=PE).moments) == 2
