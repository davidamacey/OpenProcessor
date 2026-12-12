"""Segments, motion and the window wait bound (``src/domain/video_analysis.py``)."""

from __future__ import annotations

import pytest

from src.domain.video_analysis import (
    SAMPLE_EVERY_S,
    SEGMENT_COSINE_DISTANCE,
    cosine_distance,
    gap_s,
    shown_span,
    still_shapes,
    window_wait_bound_s,
)


SAME = [1.0, 0.0]
CLOSE = [0.99, 0.1]  # about 0.005 away
FAR = [0.0, 1.0]  # a right angle: distance 1.0


def test_cosine_distance_of_equal_orthogonal_and_opposite_vectors() -> None:
    assert cosine_distance(SAME, [2.0, 0.0]) == pytest.approx(0.0)
    assert cosine_distance(SAME, FAR) == pytest.approx(1.0)
    assert cosine_distance(SAME, [-1.0, 0.0]) == pytest.approx(2.0)
    assert cosine_distance(SAME, [0.0, 0.0]) == 1.0


def test_a_cut_starts_a_segment_and_a_calm_still_stays_in_it() -> None:
    shapes = still_shapes([SAME, CLOSE, FAR, [0.1, 0.99]], first_segment=0)
    assert [s.segment_no for s in shapes] == [0, 0, 1, 1]
    assert shapes[0].motion is None
    assert shapes[1].motion == pytest.approx(cosine_distance(SAME, CLOSE))
    assert shapes[2].motion == pytest.approx(cosine_distance(CLOSE, FAR))
    assert shapes[3].motion is not None
    assert shapes[3].motion < SEGMENT_COSINE_DISTANCE


def test_a_resume_numbers_its_first_segment_after_the_stored_ones() -> None:
    shapes = still_shapes([SAME, CLOSE], first_segment=4)
    assert [s.segment_no for s in shapes] == [4, 4]
    assert shapes[0].motion is None
    assert shapes[1].motion == pytest.approx(cosine_distance(SAME, CLOSE))


def test_a_previous_vector_gives_the_first_still_motion_and_may_cut() -> None:
    (shape,) = still_shapes([FAR], first_segment=2, previous=SAME)
    assert shape.segment_no == 3
    assert shape.motion == pytest.approx(1.0)


def test_no_stills_no_shapes() -> None:
    assert still_shapes([], first_segment=0) == []


def test_the_wait_bound_is_the_window_over_half_the_4k_bar_per_slot_plus_two_minutes() -> None:
    assert window_wait_bound_s(16) == pytest.approx(60 * 16 / 4 + 120)
    assert window_wait_bound_s(1) == pytest.approx(60 / 4 + 120)
    assert window_wait_bound_s(0) == window_wait_bound_s(1)


def test_a_served_span_is_at_least_one_sample_interval_long_and_a_longer_one_is_kept() -> None:
    assert shown_span(12.0, 12.0, SAMPLE_EVERY_S) == (12.0, 12.0 + SAMPLE_EVERY_S)
    assert shown_span(12.0, 12.5, SAMPLE_EVERY_S) == (12.0, 12.0 + SAMPLE_EVERY_S)
    assert shown_span(12.0, 20.0, SAMPLE_EVERY_S) == (12.0, 20.0)


def test_a_span_is_at_least_the_videos_own_step_and_frames_join_within_one_and_a_half_steps() -> (
    None
):
    assert shown_span(12.0, 12.0, 10.0) == (12.0, 22.0)
    assert shown_span(12.0, 15.0, 10.0) == (12.0, 22.0)
    assert shown_span(12.0, 40.0, 10.0) == (12.0, 40.0)
    assert gap_s(SAMPLE_EVERY_S) == 3.0
    assert gap_s(10.0) == 15.0


def test_the_reopen_reasons_are_the_frozen_list_of_migration_0077() -> None:
    from src.db.migrations.schema_0077 import changes
    from src.domain.video_analysis import REOPEN_REASONS

    assert tuple(changes.REOPEN_REASONS) == REOPEN_REASONS


def test_the_reopen_statements_carry_the_indexs_own_predicate_as_literals() -> None:
    from src.db.migrations.schema_0077 import changes
    from src.db.repos import video_reanalysis_reads as reads

    assert reads._REASON_LIST == changes._REASON_LIST
    for statement in (reads._REOPEN, reads._WAITING):
        assert f'l.reason IN ({changes._REASON_LIST})' in ' '.join(str(statement).split())
        assert "l.state IN ('failed', 'skipped')" in ' '.join(str(statement).split())
