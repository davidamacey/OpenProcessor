"""Plans of the prompt pass's reads (plan 13, card VC8; pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans``, through its ``world`` fixture, as the application role under
row-level security; the statements are the repository's own text, not a copy.
"""

from __future__ import annotations

from typing import Any

import pytest
import test_video_plans as video_plans
from _library9_frame import explain, named
from _library_seed import vacuum
from fixtures.seed_cache import Seed

from src.db.repos import video_prompt_reads as reads
from src.services.library.video import prompts_job


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


def _seed(conn: Any) -> dict[str, str]:
    return video_plans.seed_video_world(conn)


PG_MODULE_OWN_SEED = Seed(_seed, defer_foreign_keys=video_plans.VIDEO_WORLD_TABLES)


@pytest.fixture(scope='module')
def boxed_world(world: tuple[Any, dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
    """The world with a prompt box and an object box on every kept still, as the pass leaves a library."""
    conn, params = world
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, class_name, '
        "analyser_id, box, score) SELECT project_id, photo_key, video_frame_key, s.source, 0, 'forklift', "
        "(SELECT min(analyser_id) FROM analysers), '{0.1,0.1,0.5,0.5}', 0.9 "
        "FROM video_frames, (VALUES ('object'), ('open_vocab')) AS s(source) "
        'WHERE project_id = %s AND still_key IS NOT NULL',
        (params['p'],),
    )
    conn.execute('RESET session_replication_role')
    vacuum(conn, 'video_still_boxes')
    return conn, params


def test_vp1_a_videos_kept_stills_are_paged_by_the_time_index_with_a_cursor_and_no_offset(
    world: tuple[Any, dict[str, Any]],
) -> None:
    """``kept_stills_page``: ``uq_video_frames_time`` (``photo_key``, ``t_s``) serves the filter on the video, the
    cursor on the time and the order; the frames table is never scanned."""
    conn, params = world
    bound = {
        'photo': params['video'],
        'after_t': reads.FIRST_STILL_AFTER_S,
        'limit': prompts_job.PAGE,
    }
    found = explain(conn, named(reads._PAGE), bound, project=params['p'])
    assert 'uq_video_frames_time' in found, found
    assert 'Seq Scan on video_frames' not in found, found
    assert 'Sort' not in found, found


def test_vp2_the_classes_on_a_page_of_stills_are_read_by_the_unique_key_of_the_boxes(
    boxed_world: tuple[Any, dict[str, Any]],
) -> None:
    """``classes_on_stills``: the unique key leads with ``video_frame_key``; no scan of the boxes."""
    conn, params = boxed_world
    bound = {'frames': params['frames'][:8], 'sources': list(reads.OTHER_SOURCES)}
    found = explain(conn, named(reads._CLASSES), bound, project=params['p'])
    assert 'uq_video_still_boxes_frame_source' in found, found
    assert 'Seq Scan on video_still_boxes' not in found, found
