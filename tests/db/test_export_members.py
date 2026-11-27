"""The export record on a real database, and the plans of its statements (pending the wave run).

The repository functions run as the application role over a project of 2,000 photos and 100
exports of 2,000 members each (200,000 member rows); ``ANALYZE`` runs inside the tests and no
planner option is set. The plan tests (pattern of ``test_events_cursor.py``) read ``EXPLAIN`` and
name the index: the member insert arbitrates on the primary key of ``dataset_export_photos``,
``delete_export`` reaches its row by the primary key of ``dataset_exports``, and the cascade
statement that PostgreSQL runs for the member rows reaches them by the primary key too.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import new_project

from src.db.repos import dataset_exports as repo
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 2_000
EXPORTS = 100
EMPTY_EXPORTS = 20_000


@pytest.fixture(scope='module')
def world(pg: Any) -> tuple[Any, uuid.UUID, list[int], list[uuid.UUID]]:
    """``(server, project, photo keys ascending, export ids)``: every export holds every photo."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            'height, frame, decode_route, source) SELECT %s, gen_random_uuid(), '
            "decode(repeat('00', 16), 'hex'), 'k' || g, 1, 1, 1, 1, 'x', 'camera' "
            'FROM generate_series(1, %s) g',
            (project, PHOTOS),
        )
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', (project,)
            )
        ]
        exports = [
            r[0]
            for r in conn.execute(
                'INSERT INTO dataset_exports (project_id, kind, class_names, manifest_sha256, '
                "artifact_prefix, split_seed) SELECT %s, 'yolo', '{car}', 'x', 'exports/e' || g, 1 "
                'FROM generate_series(1, %s) g RETURNING id',
                (project, EXPORTS),
            )
        ]
        conn.execute(
            'INSERT INTO dataset_export_photos (export_id, project_id, photo_key) '
            'SELECT e.id, %s, p.photo_key FROM dataset_exports e '
            'CROSS JOIN photos p WHERE e.project_id = %s AND p.project_id = %s',
            (project, project, project),
        )
        # a deployment keeps many finished exports: the primary-key read is measured at that size
        conn.execute(
            'INSERT INTO dataset_exports (project_id, kind, class_names, manifest_sha256, '
            "artifact_prefix, split_seed) SELECT %s, 'yolo', '{car}', 'x', 'exports/f' || g, 1 "
            'FROM generate_series(1, %s) g',
            (project, EMPTY_EXPORTS),
        )
        conn.execute('ANALYZE dataset_exports')
        conn.execute('ANALYZE dataset_export_photos')
    return pg, project, keys, exports


def _count(pg: Any, sql: str, *params: Any) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(sql, params).fetchone()
    assert row is not None
    return int(row[0])


async def _new_export(project: uuid.UUID, keys: list[int]) -> uuid.UUID:
    async with async_session_factory()() as session, project_tx(session, project):
        export_id = await repo.new_export_id(session)
        await repo.insert_export(
            session,
            project,
            export_id,
            kind='single_class',
            class_names=['car', 'bus'],
            manifest_sha256='ab' * 32,
            artifact_prefix=f'projects/p/derived/exports/{export_id}',
            split_seed=11,
            job_id=None,
            photo_keys=keys,
        )
    return export_id


@pytest.mark.asyncio
async def test_an_export_stores_its_class_names_and_one_member_per_key(world: Any) -> None:
    pg, project, keys, _ = world
    export_id = await _new_export(project, keys[:50])
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT kind, class_names, split_seed, job_id FROM dataset_exports WHERE id = %s',
            (export_id,),
        ).fetchone()
    assert row == ('single_class', ['car', 'bus'], 11, None)
    assert (
        _count(pg, 'SELECT count(*) FROM dataset_export_photos WHERE export_id = %s', export_id)
        == 50
    )


@pytest.mark.asyncio
async def test_a_replay_inserts_nothing(world: Any) -> None:
    pg, project, keys, _ = world
    export_id = await _new_export(project, keys[:20])
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await repo.insert_export(
            session,
            project,
            export_id,
            kind='single_class',
            class_names=['car', 'bus'],
            manifest_sha256='ab' * 32,
            artifact_prefix=f'projects/p/derived/exports/{export_id}',
            split_seed=11,
            job_id=None,
            photo_keys=keys[:20],
        )
    assert stored == 0
    assert _count(pg, 'SELECT count(*) FROM dataset_exports WHERE id = %s', export_id) == 1
    assert (
        _count(pg, 'SELECT count(*) FROM dataset_export_photos WHERE export_id = %s', export_id)
        == 20
    )


@pytest.mark.asyncio
async def test_deleting_an_export_takes_its_members_and_no_others(world: Any) -> None:
    pg, project, keys, _ = world
    gone, kept = await _new_export(project, keys[:30]), await _new_export(project, keys[:30])
    async with async_session_factory()() as session, project_tx(session, project):
        assert await session.run_sync(lambda sync: repo.delete_export(sync, gone)) is True
        assert await session.run_sync(lambda sync: repo.delete_export(sync, gone)) is False
    assert _count(pg, 'SELECT count(*) FROM dataset_exports WHERE id = %s', gone) == 0
    assert _count(pg, 'SELECT count(*) FROM dataset_export_photos WHERE export_id = %s', gone) == 0
    assert _count(pg, 'SELECT count(*) FROM dataset_export_photos WHERE export_id = %s', kept) == 30


def _plan(pg: Any, sql: str, *params: Any) -> str:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return '\n'.join(r[0] for r in app_explain(conn, f'EXPLAIN {sql}', params))


def test_the_member_insert_arbitrates_on_the_primary_key(world: Any) -> None:
    pg, project, keys, exports = world
    # the product's own statement, its named parameters in the order the helper binds them
    statement = str(repo._INSERT_MEMBERS)
    for name in (':export_id', ':project_id', ':keys'):
        statement = statement.replace(name, '%s', 1)
    plan = _plan(
        pg,
        statement,
        exports[0],
        project,
        keys[:100],
    )
    assert 'pk_dataset_export_photos' in plan, plan


def test_delete_export_reaches_its_row_by_the_primary_key(world: Any) -> None:
    pg, _project, _keys, exports = world
    plan = _plan(pg, 'DELETE FROM dataset_exports WHERE id = %s', exports[0])
    assert 'pk_dataset_exports' in plan, plan
    assert 'Seq Scan on dataset_exports' not in plan, plan


def test_the_member_cascade_reaches_the_rows_by_the_primary_key(world: Any) -> None:
    """The statement PostgreSQL runs for ``ON DELETE CASCADE`` is a delete by ``export_id``, the
    first column of the primary key."""
    pg, _project, _keys, exports = world
    plan = _plan(pg, 'DELETE FROM dataset_export_photos WHERE export_id = %s', exports[0])
    assert 'pk_dataset_export_photos' in plan, plan
    assert 'Seq Scan on dataset_export_photos' not in plan, plan


@pytest.mark.asyncio
async def test_get_export_reads_the_kind_and_time_of_one_row(world: Any) -> None:
    _pg, project, keys, _ = world
    export_id = await _new_export(project, keys[:5])
    async with async_session_factory()() as session, project_tx(session, project):
        record = await repo.get_export(session, project, export_id)
        gone = await repo.get_export(session, project, uuid.uuid4())
    assert record is not None
    assert record.kind == 'single_class'
    assert record.created_at is not None
    assert gone is None


def test_get_export_reaches_its_row_by_the_primary_key(world: Any) -> None:
    pg, project, _keys, exports = world
    plan = _plan(
        pg,
        'SELECT kind, created_at FROM dataset_exports WHERE id = %s AND project_id = %s',
        exports[0],
        project,
    )
    assert 'pk_dataset_exports' in plan, plan
    assert 'Seq Scan on dataset_exports' not in plan, plan
