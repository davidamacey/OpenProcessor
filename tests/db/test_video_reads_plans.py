"""Plans of the video follow-up pass's second step: the best still per vehicle track and the plates read on it (plan 15
section 4.4, pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans`` (50,000 videos, 500,000 photos), through its ``world`` fixture, as the
application role under row-level security: each statement is the repository's own text, not a copy. Run with
``OP_CH2_SEED_DATABASE`` set.
"""

from __future__ import annotations

import pytest
import test_video_plans as video_plans
from _library9_frame import assert_plan, explain, named

from src.db.repos import video_frames, video_still_boxes


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


def test_the_frames_a_window_supersedes_are_cleared_by_the_videos_frame_index(world) -> None:
    """``video_frames._CLEAR_STILLS``: the frame rows of one video that name the superseded files, read from the
    ``photo_key`` prefix of ``uq_video_frames_time`` (a video has at most 900 frames), never by a scan."""
    conn, params = world
    bound = {'p': params['p'], 'photo': params['video'], 'keys': ['a/k1.jpg', 'a/k2.jpg']}
    assert_plan(
        conn,
        bound,
        named(video_frames._CLEAR_STILLS),
        'video_frames',
        'uq_video_frames_time',
    )


def test_the_frame_of_a_final_pick_is_read_by_the_videos_frame_index(world) -> None:
    """``video_frames._FRAME_KEYS`` for the frames of the picks: ``(photo_key, t_s)`` of ``uq_video_frames_time``."""
    conn, params = world
    bound = {'p': params['p'], 'photo': params['video'], 'times': [1.0, 3.0]}
    assert_plan(
        conn,
        bound,
        named(video_frames._FRAME_KEYS),
        'video_frames',
        'uq_video_frames_time',
    )


def test_the_object_boxes_of_the_picks_are_read_back_by_their_frames(world) -> None:
    """``video_still_boxes.store_best_stills`` reads the keys of the ``object`` rows by frame key: the unique
    ``(video_frame_key, source, ordinal)`` index."""
    conn, params = world
    bound = {'p': params['p'], 'frames': params['frames'][:5]}
    assert_plan(
        conn,
        bound,
        named(video_still_boxes._OBJECT_KEYS),
        'video_still_boxes',
        'uq_video_still_boxes_frame_source',
    )
    assert video_still_boxes.store_best_stills is not None


def test_the_best_still_of_each_track_is_set_by_the_tracks_primary_key(world) -> None:
    """``video_still_boxes._SET_BEST``: one ``UPDATE ... FROM unnest`` joined to the video's tracks by the primary
    key; the table is not scanned."""
    conn, params = world
    bound = {'p': params['p'], 'photo': params['video'], 'nos': [1, 2, 3], 'keys': [10, 11, 12]}
    found = explain(conn, named(video_still_boxes._SET_BEST), bound, project=params['p'])
    assert 'Seq Scan on video_object_tracks' not in found, found
    assert 'video_object_tracks' in found, found
