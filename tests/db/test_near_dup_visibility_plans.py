"""Plans of the reads a library's near-duplicate routes make to leave out its trashed and hidden photos
(pending the wave run: PostgreSQL 18, ``_vector_world``'s hundred thousand items).

The world is the one of ``test_near_dup_filter``'s plan tests: a current image run and a current item run
with a pair group over every photo and every item, here with a ``photo_state`` row on every photo (one
in fifty trashed, one in fifty hidden). Each case runs the repository function on a session that EXPLAINs
every statement, the planner left as it is, and requires the index it must use and no sequential scan of
a large table: the shown members of a page of groups by ``ix_near_dup_members_group`` and the groups by
their lineage, the hidden keys and wire ids of a page by the photo and item keys.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
from _site_plan import run_pg
from _vector_world import WORLD_TABLES, _no_scan_of, search_world_seed
from fixtures.seed_cache import Seed, seed_handle
from test_near_dup_filter import _keys, _pair_groups, _run

from src.db.repos import library_hidden, near_dup_visibility


if TYPE_CHECKING:
    import psycopg
    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PAGE = 100
LARGE = ('public.near_dup_groups', 'public.near_dup_members', 'public.photo_state')


@dataclass
class Sized:
    project: uuid.UUID
    image_run: uuid.UUID
    item_run: uuid.UUID
    image_lineages: list[uuid.UUID]
    item_lineages: list[uuid.UUID]
    photos: list[int]
    items: list[int]
    image_ids: list[str]
    crop_ids: list[str]


def _lineages(conn: psycopg.Connection, run: uuid.UUID) -> list[uuid.UUID]:
    rows = conn.execute(
        'SELECT lineage_id FROM near_dup_groups WHERE run_id = %s ORDER BY representative_id LIMIT %s',
        (run, PAGE),
    ).fetchall()
    return [r[0] for r in rows]


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    handle = search_world_seed(conn)
    project = uuid.UUID(handle['project'])
    image_run = _run(conn, project, 'image', 'current')
    _pair_groups(conn, image_run, 'photos', 'photo_key', project)
    item_run = _run(conn, project, 'item', 'current')
    _pair_groups(conn, item_run, 'item_state', 'item_key', project)
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, trashed_at, hidden, revision, updated_at) '
        'SELECT photo_key, project_id, CASE WHEN photo_key %% 50 = 0 THEN now() END, '
        'photo_key %% 50 = 1, 1, now() FROM photos WHERE project_id = %s '
        'ON CONFLICT (photo_key) DO NOTHING',
        (project,),
    )
    for table in ('near_dup_groups', 'near_dup_members', 'photo_state'):
        conn.execute(f'ANALYZE {table}')
    return {
        **handle,
        'image_run': str(image_run),
        'item_run': str(item_run),
        'image_lineages': [str(x) for x in _lineages(conn, image_run)],
        'item_lineages': [str(x) for x in _lineages(conn, item_run)],
        'photos': _keys(conn, 'photos', 'photo_key', project)[:PAGE],
        'items': _keys(conn, 'items', 'item_key', project)[:PAGE],
        'image_ids': [
            r[0].hex
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, PAGE),
            )
        ],
        'crop_ids': [
            r[0].hex
            for r in conn.execute(
                'SELECT crop_id FROM items WHERE project_id = %s ORDER BY item_key LIMIT %s',
                (project, PAGE),
            )
        ],
    }


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        *WORLD_TABLES,
        'near_dup_runs',
        'near_dup_groups',
        'near_dup_members',
        'photo_state',
    ),
)


@pytest.fixture(scope='module')
def sized(pg: PgDatabase) -> Sized:
    handle = seed_handle(pg, PG_SEED)
    return Sized(
        uuid.UUID(handle['project']),
        uuid.UUID(handle['image_run']),
        uuid.UUID(handle['item_run']),
        [uuid.UUID(x) for x in handle['image_lineages']],
        [uuid.UUID(x) for x in handle['item_lineages']],
        handle['photos'],
        handle['items'],
        handle['image_ids'],
        handle['crop_ids'],
    )


@pytest.mark.parametrize('level', ['image', 'item'])
def test_the_shown_members_of_a_page_of_groups_are_read_by_the_group_index(
    pg: PgDatabase, sized: Sized, level: str
) -> None:
    run = sized.image_run if level == 'image' else sized.item_run
    lineages = sized.image_lineages if level == 'image' else sized.item_lineages
    found, plans = run_pg(
        pg, lambda s: near_dup_visibility.group_visibility(s, run, level, 'dedup', lineages)
    )
    assert len(plans) == 1, plans
    assert any('ix_near_dup_members_group' in p for p in plans), plans
    assert any('ix_near_dup_groups_lineage' in p or 'ix_near_dup_groups_run' in p for p in plans), (
        plans
    )
    for table in LARGE:
        _no_scan_of(plans, table)
    assert found


@pytest.mark.parametrize('level', ['image', 'item'])
def test_the_hidden_keys_of_a_page_are_read_by_the_photo_and_item_keys(
    pg: PgDatabase, sized: Sized, level: str
) -> None:
    keys = sized.photos if level == 'image' else sized.items
    _, plans = run_pg(
        pg, lambda s: library_hidden.hidden_member_keys(s, sized.project, level, keys)
    )
    assert len(plans) == 1, plans
    for table in (*LARGE, 'public.item_state'):
        _no_scan_of(plans, table)


@pytest.mark.parametrize('level', ['image', 'item'])
def test_the_hidden_wire_ids_of_a_page_are_read_by_their_unique_ids(
    pg: PgDatabase, sized: Sized, level: str
) -> None:
    ids = sized.image_ids if level == 'image' else sized.crop_ids
    _, plans = run_pg(pg, lambda s: library_hidden.hidden_wire_ids(s, sized.project, level, ids))
    assert len(plans) == 1, plans
    for table in (*LARGE, 'public.item_state', 'public.photos', 'public.items'):
        _no_scan_of(plans, table)
