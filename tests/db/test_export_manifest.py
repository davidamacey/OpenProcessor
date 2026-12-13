"""The export manifest on a real database (pending the wave run).

The writer runs as the application role over a project of 200,000 photos with one item each, half
validated; ``ANALYZE`` runs inside the fixture and the plan helper. The first group reads the file
back against the table, the second shows one snapshot while labelling goes on and no transaction
left open, the third reads ``EXPLAIN`` of the statements (pattern of ``test_events_cursor.py``, no
planner option set): the cursor is a nested loop of index probes in ``item_key`` order
and no joined set is sorted, and no statement reads ``item_state`` sequentially.
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import new_project, seed_items
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.repos import export_reads as repo
from src.db.session import async_session_factory, project_tx
from src.services.curation.export_source import DbExportSource


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 200_000


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = new_project(conn)
    seed_items(conn, project, PHOTOS)
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 5)', (project,)
    )
    conn.execute(
        'INSERT INTO project_classes (project_id, class_id, name, name_key) '
        "SELECT %s, g, 'class ' || g, 'class_' || g FROM generate_series(0, 4) g",
        (project,),
    )
    conn.execute('ANALYZE photos')
    return {'project': str(project)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state'))


@pytest.fixture(scope='module')
def world(pg: Any) -> tuple[Any, uuid.UUID]:
    return pg, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def _scalar(pg: Any, sql: str, *params: Any) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchone()[0]  # type: ignore[index]


async def _write(project: uuid.UUID, path: Path) -> int:
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            cohort = await repo.export_cohort(session, project, None, excluded_detector_ids=())
        async with project_tx(session, project):
            return await repo.write_export_manifest(session, cohort, path, excluded_detector_ids=())


@pytest.mark.asyncio
async def test_the_manifest_holds_every_exportable_item_in_key_order(
    world: Any, tmp_path: Path
) -> None:
    pg, project = world
    written = await _write(project, tmp_path / 'm.jsonl')
    rows = list(repo.read_manifest_rows(tmp_path / 'm.jsonl'))
    expected = _scalar(
        pg,
        'SELECT count(*) FROM item_state WHERE project_id = %s AND class_validated '
        'AND NOT excluded AND review_dismissed_at IS NULL',
        project,
    )
    assert written == len(rows) == expected > 0
    keys = [r['item_key'] for r in rows]
    assert keys == sorted(keys)
    assert all(r['class_name'] and r['storage_key'] and r['photo_items'] == 1 for r in rows)


@pytest.mark.asyncio
async def test_an_export_during_labelling_reflects_one_snapshot(
    world: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pg, project = world
    before = _scalar(
        pg, 'SELECT count(*) FROM item_state WHERE project_id = %s AND class_validated', project
    )
    monkeypatch.setattr(repo, 'MANIFEST_CHUNK', 500)
    labelled = {'done': False}
    original = repo._line

    def _line_then_label(row: Any) -> str:
        if not labelled['done']:
            labelled['done'] = True
            with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
                conn.execute(
                    'UPDATE item_state SET class_validated = true WHERE project_id = %s', (project,)
                )
        return original(row)

    monkeypatch.setattr(repo, '_line', _line_then_label)
    written = await _write(project, tmp_path / 'm.jsonl')
    assert labelled['done']
    assert written == before
    after = _scalar(
        pg, 'SELECT count(*) FROM item_state WHERE project_id = %s AND class_validated', project
    )
    assert after == PHOTOS > written


def _own_project(pg: Any, photos: int = 200) -> uuid.UUID:
    """A small project the test may change; the module's project stays as seeded."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, photos)
    return project


def _add_negative_frame(pg: Any, project: uuid.UUID, photo_key: int, import_id: uuid.UUID) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id, label_state) '
            "VALUES (%s, %s, 'import', %s, 'negative')",
            (photo_key, project, import_id),
        )


def _new_import(pg: Any, project: uuid.UUID) -> uuid.UUID:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(  # type: ignore[index]
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'k', 'yolo', '[]', '{}') RETURNING id",
            (project,),
        ).fetchone()[0]


@pytest.mark.asyncio
async def test_a_change_between_the_scope_and_the_manifest_does_not_split_the_export(
    world: Any, tmp_path: Path
) -> None:
    pg, _ = world
    project = _own_project(pg)
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            cohort = await repo.export_cohort(session, project, None, excluded_detector_ids=())
        # A labeller commits between the scope and the manifest: the whole export sees it.
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'UPDATE item_state SET class_validated = NOT class_validated WHERE project_id = %s',
                (project,),
            )
            keys = {
                r[0]
                for r in conn.execute(
                    'SELECT item_key FROM item_state WHERE project_id = %s AND class_validated',
                    (project,),
                )
            }
        async with project_tx(session, project):
            written = await repo.write_export_manifest(
                session,
                cohort,
                tmp_path / 'm.jsonl',
                excluded_detector_ids=(),
                negatives_project=project,
            )
    rows = list(repo.read_manifest_rows(tmp_path / 'm.jsonl'))
    assert written == len(rows) == len(keys) > 0
    assert {r['item_key'] for r in rows} == keys


@pytest.mark.asyncio
async def test_the_negative_frames_are_read_in_the_same_snapshot_as_the_items(
    world: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pg, _ = world
    project = _own_project(pg)
    import_id = _new_import(pg, project)
    first = _scalar(pg, 'SELECT min(photo_key) FROM photos WHERE project_id = %s', project)
    _add_negative_frame(pg, project, first, import_id)
    added = {'done': False}
    original = repo._line

    def _line_then_add(row: Any) -> str:
        if not added['done']:
            added['done'] = True
            _add_negative_frame(pg, project, first + 1, import_id)
        return original(row)

    monkeypatch.setattr(repo, '_line', _line_then_add)
    async with async_session_factory()() as session, project_tx(session, project):
        cohort = await repo.export_cohort(session, project, None, excluded_detector_ids=())
    async with async_session_factory()() as session, project_tx(session, project):
        await repo.write_export_manifest(
            session,
            cohort,
            tmp_path / 'm.jsonl',
            excluded_detector_ids=(),
            negatives_project=project,
        )
    assert added['done']
    assert [f['photo_key'] for f in repo.read_negative_rows(tmp_path / 'm.jsonl')] == [first]
    assert _scalar(pg, 'SELECT count(*) FROM photo_provenance WHERE project_id = %s', project) == 2


@pytest.mark.asyncio
async def test_an_export_records_its_photos_from_the_manifest_through_the_source(
    world: Any, tmp_path: Path
) -> None:
    pg, _ = world
    project = _own_project(pg)
    async with async_session_factory()() as session:
        source = DbExportSource(session, project)
        export_id = await source.new_export_id()
        await source.write_manifest(
            tmp_path / 'm.jsonl', None, excluded_detector_ids=(), negatives=False
        )
        keys = {r['photo_key'] for r in repo.read_manifest_rows(tmp_path / 'm.jsonl')}
        kept = sorted(keys)[: len(keys) // 2]  # the export sampled the rest out
        stored = await source.record_export(
            export_id,
            kind='yolo',
            class_names=['class 0'],
            manifest_sha256='0' * 64,
            artifact_prefix=f'projects/p/exports/{export_id}',
            split_seed=7,
            photo_keys=kept,
        )
    assert stored == len(kept) > 0
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        members = {
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM dataset_export_photos WHERE export_id = %s', (export_id,)
            )
        }
    assert members == set(kept)
    assert _scalar(pg, 'SELECT split_seed FROM dataset_exports WHERE id = %s', export_id) == 7


@pytest.mark.asyncio
async def test_no_transaction_stays_open_once_the_manifest_is_written(
    world: Any, tmp_path: Path
) -> None:
    pg, project = world
    await _write(project, tmp_path / 'm.jsonl')
    assert (
        _scalar(
            pg,
            'SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() '
            "AND state LIKE 'idle in transaction%%' AND pid <> pg_backend_pid()",
        )
        == 0
    )


def _sorted_lines(plan: str) -> list[str]:
    """The text of everything under each ``Sort`` node of ``plan`` (its subtree), one string each."""
    lines = plan.splitlines()
    found: list[str] = []
    for i, line in enumerate(lines):
        if 'Sort' not in line.split('(')[0] or 'Sort Key' in line:
            continue
        depth = len(line) - len(line.lstrip(' ->'))
        subtree = [line]
        for below in lines[i + 1 :]:
            if len(below) - len(below.lstrip(' ->')) <= depth:
                break
            subtree.append(below)
        found.append('\n'.join(subtree[1:]))
    return found


def _explain(pg: Any, statement: Any) -> str:
    compiled = statement.compile(dialect=postgresql.dialect())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # no planner option: 200,000 photos (a 100,000-row cohort) is the size where the index is
        # the planner's own choice
        conn.execute('ANALYZE item_state')
        conn.execute('ANALYZE photos')
        return '\n'.join(r[0] for r in app_explain(conn, f'EXPLAIN {compiled}', compiled.params))


@pytest.mark.asyncio
async def test_the_manifest_cursor_reads_item_state_by_its_key_without_a_sort(world: Any) -> None:
    pg, project = world
    async with async_session_factory()() as session, project_tx(session, project):
        cohort = await repo.export_cohort(session, project, None, excluded_detector_ids=())
    plan = _explain(pg, repo._manifest_statement(cohort, excluded_detector_ids=()))
    for node in _sorted_lines(plan):  # a sort, if any, holds the cohort alone
        assert not re.search(r'Join|Nested Loop', node), plan
    assert 'pk_photos' in plan, plan
    assert 'ix_item_state_photo_rank' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan


@pytest.mark.asyncio
async def test_the_capped_count_stops_at_the_cap(world: Any) -> None:
    pg, project = world
    async with async_session_factory()() as session, project_tx(session, project):
        cohort = await repo.export_cohort(session, project, None, excluded_detector_ids=())
        assert await repo.count_export_cohort(session, cohort, 100) == (100, True)
        exportable = _scalar(
            pg,
            'SELECT count(*) FROM item_state WHERE project_id = %s AND class_validated '
            'AND NOT excluded AND review_dismissed_at IS NULL',
            project,
        )
        assert 100 < exportable < PHOTOS + 1
        assert await repo.count_export_cohort(session, cohort, PHOTOS) == (exportable, False)
    plan = _explain(pg, cohort.limit(101))
    assert 'Limit' in plan


@pytest.mark.asyncio
async def test_the_last_item_change_is_the_newest_item_write(world: Any) -> None:
    pg, project = world
    newest = _scalar(pg, 'SELECT max(updated_at) FROM item_state WHERE project_id = %s', project)
    async with async_session_factory()() as session, project_tx(session, project):
        assert await repo.last_item_change(session, project) == newest
        assert await repo.last_item_change(session, uuid.uuid4()) is None


def test_the_last_item_change_reads_the_head_of_the_updated_index(world: Any) -> None:
    pg, project = world
    statement = repo.last_item_change_statement(project).compile(
        dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True}
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(r[0] for r in app_explain(conn, f'EXPLAIN {statement}'))
    assert 'ix_item_state_updated' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'Sort' not in plan, plan
