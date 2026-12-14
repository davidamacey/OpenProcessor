"""Plan of the object arm of the library search (pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans``, through its ``world`` fixture, as the application role under
row-level security: the statement is the repository's own text, not a copy.
"""

from __future__ import annotations

from typing import Any

import pytest
import test_video_plans as video_plans
from _library9_frame import explain, named
from _library_seed import vacuum
from _site_plan import assert_plan, plan_of, plan_of_call
from fixtures.seed_cache import Seed


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


def _seed(conn: Any) -> dict[str, str]:
    return video_plans.seed_video_world(conn)


PG_MODULE_OWN_SEED = Seed(_seed)

_WHERE = ['s.trashed_at IS NULL', 'NOT s.locked']


def test_v45_the_videos_of_a_typed_class_walk_the_class_index_and_probe_each_videos_state_by_key(
    world,
) -> None:
    """Pending the wave run: V45, the object arm (``video_object_reads.best_tracks``). The tracks of the named
    classes are read by ``ix_video_object_tracks_class`` (the project and the class, newest video first, at most
    the read bound), reduced to one per video, and each video is kept by a primary-key probe of ``photo_state``;
    neither table is scanned."""
    from src.db.repos import video_object_reads as reads

    conn, params = world
    bound = {
        **params,
        'object_project': params['p'],
        'object_names': ['dog', 'cat'],
        'object_read_cap': reads.BEST_READ_MAX,
        'object_cap': 500,
    }
    found = explain(conn, named(reads.best_tracks_text(_WHERE)), bound, project=params['p'])
    assert 'ix_video_object_tracks_class' in found, found
    assert 'Seq Scan on video_object_tracks' not in found, found
    assert 'Seq Scan on photo_state' not in found, found


@pytest.fixture(scope='module')
def items_world(world):
    """The frame's photos (not its videos) with one detected item each, the class one of ten and the confidence
    spread, so the class index holds 45,000 items of a class among 450,000."""
    conn, params = world
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) SELECT project_id, photo_key, gen_random_uuid() '
        "FROM photo_state WHERE project_id = %s AND media_kind = 'photo' ORDER BY photo_key",
        (params['p'],),
    )
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, geometry_source, '
        'geometry_revision, region_revision, created_at, updated_at, class_id, class_confidence) '
        "SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, '{0,0,1,1}', 1, 1, 'detector', 0, 0, now(), "
        'now(), 1 + i.photo_key %% 10, 0.3 + (i.photo_key %% 7) / 10.0 FROM items i WHERE i.project_id = %s '
        'ORDER BY i.item_key',
        (params['p'],),
    )
    conn.execute('RESET session_replication_role')
    vacuum(conn, 'items', 'item_state')
    return conn, params


def test_v46_the_photos_of_a_class_walk_the_class_index_and_probe_each_photos_state_by_key(
    items_world,
) -> None:
    """Pending the wave run: V46, the photo half of a class chip's own list (``library_search_reads.best_items``).
    The items of the family's classes are read by ``ix_item_state_class_updated`` (the project and the class),
    reduced to one row per photo, the strongest candidates (at most the bound) are kept by a primary-key probe of
    ``photo_state``; neither table is scanned. A first version probed every photo of the class and the planner
    hash-joined a scan of ``photo_state`` at 100,000 photos of the family."""
    from src.db.repos import library_search_reads as reads

    conn, params = items_world
    bound = {
        **params,
        'class_project': params['p'],
        'class_ids': [2, 3],
        'class_read_cap': reads.BEST_CANDIDATES_MAX,
        'class_cap': 500,
    }
    found = explain(conn, named(reads.best_items_text(_WHERE)), bound, project=params['p'])
    assert 'ix_item_state_class_updated' in found, found
    assert 'Seq Scan on item_state' not in found, found
    assert 'Seq Scan on photo_state' not in found, found


def test_the_class_list_statement_and_its_function_walk_the_class_index(items_world) -> None:
    from sqlalchemy import text

    from src.db.repos import library_search_reads as reads

    conn, params = items_world
    bound = {
        'class_project': params['p'],
        'class_ids': [2, 3],
        'class_read_cap': reads.BEST_CANDIDATES_MAX,
        'class_cap': 500,
    }
    plan = plan_of(conn, text(reads.best_items_sql(_WHERE)), bound, project=params['p'])
    assert_plan(plan, ('ix_item_state_class_updated',), never_scanned=('item_state', 'photo_state'))
    plan = plan_of_call(
        conn,
        lambda s: reads.best_items(s, params['p'], [2, 3], _WHERE, {}, cap=500),
        project=params['p'],
    )
    assert_plan(plan, ('ix_item_state_class_updated',), never_scanned=('item_state', 'photo_state'))
