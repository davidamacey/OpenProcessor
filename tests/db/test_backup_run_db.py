"""The backup run's database parts on a real PostgreSQL (pending the wave run): the exported snapshot, the exact
counts, the originals' aggregate, and a run's own rows.

The order of the restic calls and the refusals are in ``tests/backup/test_backup_run.py`` (no database).
"""

from __future__ import annotations

import hashlib
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _research_seed import make_project

from src.db.repos import backup_runs as runs_repo
from src.db.session import async_session_factory, deployment_tx
from src.services.backup.manifest import SnapshotExport


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase
    from sqlalchemy.ext.asyncio import AsyncEngine

pytestmark = pytest.mark.db


@pytest.fixture
def conn(pg_env: PgDatabase):
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as connection:
        yield connection


def _photo(conn: Any, project: uuid.UUID, storage_key: str, size: int = 10) -> None:
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, %s, %s, %s, %s, 640, 480, 1, 'gpu', 'test')",
        (project, uuid.uuid4(), uuid.uuid4().bytes, storage_key, size),
    )


def test_the_manifest_counts_equal_count_star_of_every_table(pg_env: PgDatabase, conn: Any) -> None:
    project = make_project(conn, f'bk-{uuid.uuid4().hex[:6]}')
    for i in range(3):
        _photo(conn, project, f'source/{i}.jpg')
    export = SnapshotExport()
    export.open()
    try:
        counts = export.facts.row_counts
        expected = {
            name: conn.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]  # nosec B608
            for name in counts
            if '.' not in name
        }
    finally:
        export.close()
    assert counts['photos'] >= 3
    for name, number in expected.items():
        assert counts[name] == number, name
    public = {
        r[0]
        for r in conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        ).fetchall()
    }
    assert public <= set(counts)
    assert not [n for n in counts if n.startswith(('pg_', 'information_schema'))]


def test_the_originals_of_each_project_are_counted_with_their_bytes_and_a_hash_of_their_keys(
    pg_env: PgDatabase, conn: Any
) -> None:
    project = make_project(conn, f'bk-{uuid.uuid4().hex[:6]}')
    keys = sorted(f'store/projects/7/originals/{c * 2}/{c * 64}' for c in 'abc')
    for key in keys:
        _photo(conn, project, key, size=100)
    _photo(conn, project, 'source/read-in-place.jpg', size=999)
    export = SnapshotExport()
    export.open()
    try:
        found = export.facts.originals[str(project)]
    finally:
        export.close()
    assert found['count'] == 3
    assert found['bytes'] == 300
    assert found['keys_sha256'] == hashlib.sha256('\n'.join(keys).encode()).hexdigest()


def test_a_photo_stored_after_the_export_is_neither_counted_nor_named_and_the_snapshot_can_be_imported(
    pg_env: PgDatabase, conn: Any
) -> None:
    project = make_project(conn, f'bk-{uuid.uuid4().hex[:6]}')
    # keys no other test of this database holds: the snapshot names every project's photos
    before = f'store/projects/7/originals/aa/{uuid.uuid4().hex * 2}'
    after = f'store/projects/7/originals/bb/{uuid.uuid4().hex * 2}'
    _photo(conn, project, before)
    export = SnapshotExport()
    export.open()
    try:
        _photo(conn, project, after)
        assert export.named_keys([before, after]) == {before}
        export.ping()
        with psycopg.connect(pg_env.conninfo('owner')) as importer:
            importer.execute('BEGIN ISOLATION LEVEL REPEATABLE READ')
            importer.execute(f"SET TRANSACTION SNAPSHOT '{export.snapshot_id}'")  # nosec B608
            seen = importer.execute(
                'SELECT count(*) FROM photos WHERE storage_key = ANY(%s)', ([before, after],)
            ).fetchone()
            importer.rollback()
    finally:
        export.close()
    assert seen is not None
    assert seen[0] == 1


def test_the_exported_snapshot_is_gone_once_the_transaction_ends(
    pg_env: PgDatabase,
) -> None:
    export = SnapshotExport()
    export.open()
    snapshot_id = export.snapshot_id
    export.close()
    with psycopg.connect(pg_env.conninfo('owner')) as importer:
        importer.execute('BEGIN ISOLATION LEVEL REPEATABLE READ')
        # a well-formed identifier whose snapshot file is gone: SQLSTATE 42704 (undefined_object),
        # ``snapshot "..." does not exist`` (PostgreSQL 18, SET TRANSACTION, and the errcodes appendix)
        with pytest.raises(psycopg.errors.UndefinedObject):
            importer.execute(f"SET TRANSACTION SNAPSHOT '{snapshot_id}'")  # nosec B608


@pytest.mark.asyncio
async def test_a_run_row_is_written_running_then_finished_and_a_stale_one_is_failed(
    bound_async_engine: AsyncEngine, pg_env: PgDatabase, conn: Any
) -> None:
    key = conn.execute(
        "INSERT INTO backup_targets (name, kind, repository) VALUES (%s, 'local', '/b/r') RETURNING target_key",
        (f'bk-{uuid.uuid4().hex[:8]}',),
    ).fetchone()[0]
    stale, fresh = uuid.uuid4(), uuid.uuid4()
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await runs_repo.insert_running(session, stale, key, None)
        assert await runs_repo.fail_stale(session, key) == 1
        await runs_repo.insert_running(session, fresh, key, None)
        await runs_repo.finish(
            session,
            fresh,
            status='succeeded',
            error_code=None,
            db_snapshot='abcd1234',
            files_snapshots=['aaaa', 'bbbb'],
            schema_revision='0034_library_backup',
            manifest={'row_counts': {'photos': 3}},
            bytes_added=777,
        )
        assert await runs_repo.last_bytes_added(session, key) == 777
    rows = conn.execute(
        'SELECT run_id, status, db_snapshot, files_snapshots, manifest, finished_at IS NOT NULL, error_code '
        'FROM backup_runs WHERE target_key = %s ORDER BY run_key',
        (key,),
    ).fetchall()
    assert [r[1] for r in rows] == ['failed', 'succeeded']
    assert rows[1][2:5] == ('abcd1234', ['aaaa', 'bbbb'], {'row_counts': {'photos': 3}})
    assert all(r[5] for r in rows)
    assert [r[6] for r in rows] == ['backup_interrupted', None]


@pytest.mark.asyncio
async def test_the_keys_a_photo_holds_are_read_fresh(
    bound_async_engine: AsyncEngine, pg_env: PgDatabase, conn: Any
) -> None:
    project = make_project(conn, f'bk-{uuid.uuid4().hex[:6]}')
    held = f'store/projects/9/originals/cc/{"c" * 64}'
    _photo(conn, project, held)
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        assert await runs_repo.keys_held(session, [held, 'store/projects/9/originals/dd/gone']) == {
            held
        }
        assert await runs_repo.keys_held(session, []) == set()
