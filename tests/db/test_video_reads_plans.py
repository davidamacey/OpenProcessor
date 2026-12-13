"""Plans of the video follow-up pass's second step: the best still per vehicle track and the plates read on it (plan 15
section 4.4, pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans`` (50,000 videos, 500,000 photos), through its ``world`` fixture, as the
application role under row-level security: each statement is the repository's own text, not a copy. Run with
``OP_CH2_SEED_DATABASE`` set.
"""

from __future__ import annotations

from typing import Any

import pytest
import test_video_plans as video_plans
from _library9_frame import assert_plan, explain, named
from fixtures.seed_cache import Seed

from src.db.repos import (
    still_box_texts,
    video_frames,
    video_plate_reads as reads,
    video_still_boxes,
)


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


def _seed(conn: Any) -> dict[str, str]:
    return video_plans.seed_video_world(conn)


PG_MODULE_OWN_SEED = Seed(_seed, defer_foreign_keys=video_plans.VIDEO_WORLD_TABLES)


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


def test_the_work_list_walks_the_videos_in_key_order_and_probes_the_ledger_by_key(world) -> None:
    """``reads.videos_needing_reads``: the first analysed videos of a ``plates`` run after the cursor that no ledger row
    of the kind closes, read on ``ix_library_videos_recent`` with the ledger's primary key probed per video."""
    conn, params = world
    bound = {
        'kind': reads.KIND,
        'project': params['p'],
        'after': 0,
        'analyser': 1,
        'n': 10,
        'p': params['p'],
    }
    found = explain(conn, named(reads._WAITING), bound, project=params['p'])
    assert 'ix_library_videos_recent' in found, found
    assert 'Seq Scan on library_videos' not in found, found
    assert 'Seq Scan on analysis_ledger' not in found, found
    assert reads.videos_needing_reads is not None


def test_the_vehicle_stills_of_a_video_are_read_by_the_tracks_primary_key(world) -> None:
    """``reads.vehicle_stills``: the tracks of one video by ``(photo_key, track_no)``, each joined to its box, frame
    and photo by primary or unique key; no table is scanned."""
    conn, params = world
    bound = {'photo': params['video'], 'cap': reads.STILLS_MAX, 'p': params['p']}
    found = explain(conn, named(reads._VEHICLES), bound, project=params['p'])
    for table in ('video_object_tracks', 'video_still_boxes', 'video_frames', 'photos'):
        assert f'Seq Scan on {table}' not in found, found
    assert reads.vehicle_stills is not None


def test_the_vehicle_boxes_a_write_locks_are_read_by_their_primary_key(world) -> None:
    """``reads.lock_parents``: a key set on the primary key of ``video_still_boxes``, ``FOR SHARE``."""
    conn, params = world
    bound = {'keys': [1, 2, 3], 'p': params['p']}
    assert_plan(
        conn,
        bound,
        named(reads._PARENTS),
        'video_still_boxes',
        'video_still_boxes_pkey|pk_video_still_boxes',
    )
    assert reads.lock_parents is not None


def test_the_privacy_row_is_locked_by_its_primary_key(world) -> None:
    """``reads.plate_mode_for_share``: one row by ``pk_privacy_policies``, ``FOR SHARE``."""
    conn, params = world
    bound = {'p': params['p']}
    assert_plan(
        conn,
        bound,
        'SELECT plate_mode FROM privacy_policies WHERE project_id = %(p)s FOR SHARE',
        'privacy_policies',
        'pk_privacy_policies|privacy_policies_pkey',
    )
    assert reads.plate_mode_for_share is not None


def test_the_plates_a_video_is_read_again_for_are_dropped_by_the_parent_index(world) -> None:
    """``video_still_boxes.replace_region_boxes``: the region rows under a key set of vehicle boxes, read on
    ``ix_video_still_boxes_parent``."""
    conn, params = world
    bound = {'parents': [1, 2, 3], 'p': params['p']}
    assert_plan(
        conn,
        bound,
        named(video_still_boxes._DROP_REGIONS),
        'video_still_boxes',
        'ix_video_still_boxes_parent',
    )
    assert video_still_boxes.replace_region_boxes is not None


def test_the_folded_readings_are_written_by_the_plate_boxes_primary_key(world) -> None:
    """``still_box_texts.fold_readings``: one ``UPDATE ... FROM unnest`` joined by the primary key; the table is not
    scanned."""
    conn, params = world
    bound = {
        'keys': [1, 2],
        'texts': ['AB1', 'AB2'],
        'folds': ['AB1', 'AB2'],
        'tiers': ['confident', 'partial'],
        'choices': ['readers_agree', 'ocr_only'],
        'disagreements': [False, None],
        'readers': ['plate_reader', 'plate_reader'],
        'conf_mins': [0.9, 0.5],
        'p': params['p'],
    }
    found = explain(conn, named(still_box_texts._FOLD), bound, project=params['p'])
    assert 'Seq Scan on video_still_boxes' not in found, found
    assert still_box_texts.store_readings is not None
    assert still_box_texts.fold_readings is not None
