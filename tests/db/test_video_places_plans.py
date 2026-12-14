"""Plans of the video follow-up pass's first step (plan 15 section 4.4, pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans`` (50,000 videos, three object tracks each, 500,000 photos), through its
``world`` fixture, as the application role under row-level security: the statement is the repository's own text, not
a copy. Run with ``OP_CH2_SEED_DATABASE`` set.
"""

from __future__ import annotations

from typing import Any

import pytest
import test_video_plans as video_plans
from _library9_frame import explain, named
from _site_plan import assert_statement_plan
from fixtures.seed_cache import Seed

from src.db.repos import analysers, video_track_places as places


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


def _seed(conn: Any) -> dict[str, str]:
    return video_plans.seed_video_world(conn)


PG_MODULE_OWN_SEED = Seed(_seed)


def test_the_work_list_walks_the_videos_of_the_project_in_key_order_and_probes_the_ledger_by_key(
    world,
) -> None:
    """``places.videos_needing_places``: the page is the first videos in key order after the cursor that no ledger
    row of the kind closes. The seed has no ``video_track_places`` row, so all 50,000 are waiting and the page stops
    at its limit; the project's videos are read on ``ix_library_videos_recent`` and the ledger by its primary key,
    never by a scan of either table."""
    conn, params = world
    bound = {
        **params,
        'kind': places.KIND,
        'project': params['p'],
        'after': 0,
        'analyser': 1,
        'n': 50,
    }
    found = explain(conn, named(places._WAITING), bound, project=params['p'])
    assert 'ix_library_videos_recent' in found, found
    assert 'Seq Scan on library_videos' not in found, found
    assert 'Seq Scan on analysis_ledger' not in found, found


def test_the_work_list_stays_on_the_key_index_when_most_videos_are_done(world) -> None:
    """The same page after the cursor has passed most of the library (the second half of the keys): still a range on
    the index, not a scan."""
    conn, params = world
    middle = conn.execute(
        'SELECT video_key FROM library_videos WHERE project_id = %s ORDER BY video_key OFFSET 25000 LIMIT 1',
        (params['p'],),
    ).fetchone()[0]
    bound = {'kind': places.KIND, 'project': params['p'], 'after': middle, 'analyser': 1, 'n': 50}
    found = explain(conn, named(places._WAITING), bound, project=params['p'])
    assert 'ix_library_videos_recent' in found, found
    assert 'Seq Scan on library_videos' not in found, found


def test_one_videos_clock_is_read_and_locked_by_the_unique_photo_key(world) -> None:
    """``places.lock_analysed_video``: one row by ``uq_library_videos_photo``."""
    conn, params = world
    assert_statement_plan(
        conn,
        {'photo': params['video'], 'project': params['p'], 'p': params['p']},
        named(places._CLOCK),
        'library_videos',
        'uq_library_videos_photo',
    )


def test_one_videos_tracks_are_read_by_the_primary_key_prefix(world) -> None:
    """``places.track_spans``: the tracks of one video in track order, the primary key
    ``(photo_key, track_no)``, no sort."""
    conn, params = world
    bound = {'photo': params['video'], 'cap': places.TRACKS_MAX, 'p': params['p']}
    found = explain(conn, named(places._SPANS), bound, project=params['p'])
    assert 'video_object_tracks_pkey' in found or 'pk_video_object_tracks' in found, found
    assert 'Seq Scan on video_object_tracks' not in found, found
    assert 'Sort' not in found, found


def test_the_places_of_a_video_are_written_by_the_tracks_primary_key(world) -> None:
    """``places.store_places``: one ``UPDATE ... FROM unnest`` that joins the video's tracks to the new values by the
    primary key; the table is not scanned."""
    conn, params = world
    bound = {
        'p': params['p'],
        'photo': params['video'],
        'nos': [1, 2, 3],
        'start_utc': [None, None, None],
        'end_utc': [None, None, None],
        'start_lat': [None, None, None],
        'start_lon': [None, None, None],
        'end_lat': [None, None, None],
        'end_lon': [None, None, None],
        'best_lat': [None, None, None],
        'best_lon': [None, None, None],
        'path_m': [None, None, None],
    }
    found = explain(conn, named(places._STORE), bound, project=params['p'])
    assert 'Seq Scan on video_object_tracks' not in found, found
    assert 'video_object_tracks' in found, found


def test_the_ledger_rows_a_reset_forgets_are_deleted_by_their_primary_key(world) -> None:
    """``analysers.forget_ledger_kinds``: the rows of one kind of the videos in a key set, the ledger's primary key
    ``(photo_key, kind)``."""
    conn, params = world
    bound = {
        'p': params['p'],
        'keys': params['videos'][:10],
        'kinds': ['video_track_places', 'video_object_reads'],
    }
    assert_statement_plan(
        conn,
        bound,
        named(analysers._FORGET_KINDS),
        'analysis_ledger',
        'analysis_ledger_pkey|pk_analysis_ledger',
    )
    assert analysers.forget_ledger_kinds is not None
