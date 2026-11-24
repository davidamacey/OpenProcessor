"""The erase of an uploaded original against a recorder of the same bytes, on two connections.

Database tests (``-m db``). The file step of the erasure runner (``files.remove_pending``) holds the
original's advisory lock while it counts the rows naming it and calls the front; a recorder (the
``commit_group`` order: the lock, then keep the object if it is missing, then the row) takes the same
lock first. Run in both orders, the end state never has a row naming a removed object: either the
recorder's row is counted and nothing is removed, or the recorder waits, finds the object gone and
keeps it again.
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
import threading
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.services.curation import ingest_index
from src.services.erasure import files, runner


sys.path.insert(0, str(Path(__file__).resolve().parent))

TIMEOUT_S = 120
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _job(pg: Any, project: uuid.UUID) -> uuid.UUID:
    import psycopg

    job = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
            (job, project),
        )
    return job


# The recorder's lock, as src.db.repos.photos.lock_original_hashes sends it, for one hash.
_LOCK = 'SELECT pg_advisory_xact_lock(33, hashtext(CAST(%s AS text) || %s || %s))'


class Store:
    """The front's store of originals: the keys present; ``forget_originals`` removes them."""

    def __init__(self, keys: set[str], on_forget: Any = None) -> None:
        self.keys = set(keys)
        self.on_forget = on_forget
        self.forgotten: list[list[str]] = []

    async def forget_originals(self, _project_key: int, keys: list[str]) -> int:
        if self.on_forget is not None:
            self.on_forget()
        self.forgotten.append(list(keys))
        self.keys -= set(keys)
        return len(keys)


def _world(pg: Any) -> tuple[uuid.UUID, int, int, bytes, str]:
    import psycopg
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, 'orig-lock')
    (photo,) = asyncio.run(library_photos(project, 1))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((lock_key,),) = conn.execute(
            'SELECT lock_key FROM projects WHERE id = %s', (project,)
        ).fetchall()
        conn.execute('UPDATE photos SET content_sha256 = NULL WHERE photo_key = %s', (photo,))
    sha = hashlib.sha256(uuid.uuid4().bytes).digest()
    key = f'store/projects/{lock_key}/originals/{sha.hex()[:2]}/{sha.hex()}'
    return project, lock_key, photo, sha, key


def _record(conn: Any, lock_key: int, photo: int, sha: bytes, key: str, store: Store) -> None:
    """The recorder: the lock, keep the object when it is missing, then the row naming it."""
    conn.execute(_LOCK, (lock_key, ':', sha.hex()))
    if key not in store.keys:
        store.keys.add(key)
    conn.execute('UPDATE photos SET content_sha256 = %s WHERE photo_key = %s', (sha, photo))


def _remove(
    pg: Any, project: uuid.UUID, key: str, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.db.repos import erasure as repo
    from src.db.session import async_session_factory, deployment_tx

    client = MagicMock()
    client.forget_originals = store.forget_originals
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    job = _job(pg, project)

    async def scenario() -> None:
        async with asyncio.timeout(TIMEOUT_S):
            row = await runner.open_row(job, project, 'photo')
            async with async_session_factory()() as session, deployment_tx(session, 'test'):
                await repo.finish_chunk(session, project, row.id, {}, [f'original:{key}'])
            row = repo.JobRow(row.id, project, row.state, {}, (f'original:{key}',))
            await files.remove_pending(await runner.project_of(project), row)

    asyncio.run(scenario())


def _named(pg: Any, project: uuid.UUID, sha: bytes) -> int:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((n,),) = conn.execute(
            'SELECT count(*) FROM photos WHERE project_id = %s AND content_sha256 = %s',
            (project, sha),
        ).fetchall()
    return int(n)


def test_a_recorder_first_keeps_the_original(pg: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import psycopg

    project, lock_key, photo, sha, key = _world(pg)
    store = Store({key})
    conn = psycopg.connect(pg.conninfo('super'))
    _record(conn, lock_key, photo, sha, key, store)  # holds the lock and the row, not committed
    timer = threading.Timer(1.0, conn.commit)
    timer.start()
    try:
        _remove(pg, project, key, store, monkeypatch)
    finally:
        timer.join(TIMEOUT_S)
        conn.close()

    assert store.forgotten == []
    assert _named(pg, project, sha) == 1
    assert key in store.keys


def test_an_erase_first_lets_the_recorder_keep_the_object_again(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    project, lock_key, photo, sha, key = _world(pg)
    done: list[BaseException | None] = []

    def recorder() -> None:
        try:
            with psycopg.connect(pg.conninfo('super')) as conn:
                conn.execute("SET lock_timeout = '60s'")
                _record(conn, lock_key, photo, sha, key, store)
                conn.commit()
            done.append(None)
        except psycopg.Error as exc:
            done.append(exc)

    worker = threading.Thread(target=recorder)
    store = Store(
        {key}, on_forget=worker.start
    )  # the recorder arrives while the erase holds the lock
    _remove(pg, project, key, store, monkeypatch)
    worker.join(TIMEOUT_S)

    assert done == [None]
    assert store.forgotten == [[key]]
    assert _named(pg, project, sha) == 1
    assert key in store.keys  # the row names an object that exists


# ---------------------------------------------------------------- the ingest recorder itself
#
# The real recorder, ``store_new_photos`` (``commit_group`` and the combine page call it): the
# original is kept in the store BEFORE the row transaction (``uploaded_ingest``, combine's
# ``place_files``), and the transaction takes the original's lock just before the insert. The store
# here is a real ``file://`` directory: the erase's ``forget_originals`` removes the file.

_HOLD_S = 0.5


class FileStore:
    """``forget_originals`` and ``originals_present`` of the front over a ``file://`` store directory."""

    def __init__(self, root: Path, on_forget: Any = None) -> None:
        self.root = root
        self.on_forget = on_forget
        self.forgotten: list[list[str]] = []

    def path(self, key: str) -> Path:
        return self.root.joinpath(*key.split('/')[1:])

    def keep(self, key: str) -> None:
        self.path(key).parent.mkdir(parents=True, exist_ok=True)
        self.path(key).write_bytes(b'kept')

    async def forget_originals(self, _project_key: int, keys: list[str]) -> int:
        if self.on_forget is not None:
            await self.on_forget()
        self.forgotten.append(list(keys))
        for key in keys:
            self.path(key).unlink(missing_ok=True)
        return len(keys)

    async def originals_present(self, _project_key: int, keys: list[str]) -> list[bool]:
        return [self.path(key).is_file() for key in keys]


def _new_photo(sha: bytes, key: str) -> Any:
    import os

    from src.db.repos.photos import NewPhoto

    return NewPhoto(uuid.uuid4().hex, os.urandom(16), sha, key, 10, 4, 3, 1, 'gpu', 'upload')


def _ingest_world(
    pg: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[uuid.UUID, int, bytes, str]:
    import psycopg
    from _library_gf_seed import library_project

    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path}')
    project = library_project(pg, 'orig-ingest')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((lock_key,),) = conn.execute(
            'SELECT lock_key FROM projects WHERE id = %s', (project,)
        ).fetchall()
    sha = hashlib.sha256(uuid.uuid4().bytes).digest()
    key = f'store/projects/{lock_key}/originals/{sha.hex()[:2]}/{sha.hex()}'
    return project, lock_key, sha, key


async def _ingest(
    project: uuid.UUID, lock_key: int, sha: bytes, key: str, before_commit: Any = None
) -> Any:
    from src.db.session import async_session_factory, project_tx
    from src.services.curation.ingest_index import store_new_photos

    async with async_session_factory()() as session, project_tx(session, project):
        answer = await store_new_photos(session, project, lock_key, [_new_photo(sha, key)])
        if before_commit is not None:
            await before_commit()
    return answer


async def _erase_files(pg: Any, project: uuid.UUID, key: str, store: FileStore) -> None:
    from src.db.repos import erasure as repo
    from src.db.session import async_session_factory, deployment_tx

    row = await runner.open_row(_job(pg, project), project, 'photo')
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await repo.finish_chunk(session, project, row.id, {}, [f'original:{key}'])
    row = repo.JobRow(row.id, project, row.state, {}, (f'original:{key}',))
    await files.remove_pending(await runner.project_of(project), row)


def _front(monkeypatch: pytest.MonkeyPatch, store: FileStore) -> None:
    client = MagicMock()
    client.forget_originals = store.forget_originals
    client.originals_present = store.originals_present
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    monkeypatch.setattr(ingest_index, 'get_photo_path_client', lambda: client)


def _rows_name_only_present_originals(pg: Any, project: uuid.UUID, store: FileStore) -> int:
    """The rows of the project naming a kept original; every one of them names a file present."""
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        keys = [
            k
            for (k,) in conn.execute(
                "SELECT storage_key FROM photos WHERE project_id = %s AND storage_key LIKE 'store/%%'",
                (project,),
            ).fetchall()
        ]
    assert [k for k in keys if not store.path(k).is_file()] == []
    return len(keys)


def test_an_erase_between_the_keep_and_the_ingest_row_leaves_no_row_naming_a_removed_original(
    pg: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, lock_key, sha, key = _ingest_world(pg, tmp_path, monkeypatch)
    ingest: list[asyncio.Task[Any]] = []

    async def ingest_arrives() -> None:
        # The ingest kept the original before this erase began; its row transaction reaches the
        # original's lock while the erase holds it and waits.
        ingest.append(asyncio.create_task(_ingest(project, lock_key, sha, key)))
        done, _ = await asyncio.wait(ingest, timeout=_HOLD_S)
        assert not done

    store = FileStore(tmp_path, on_forget=ingest_arrives)
    store.keep(key)
    _front(monkeypatch, store)

    async def scenario() -> Any:
        async with asyncio.timeout(TIMEOUT_S):
            await _erase_files(pg, project, key, store)
            return await ingest[0]

    answer = asyncio.run(scenario())

    assert store.forgotten == [[key]]
    assert answer.stored == {}
    assert _rows_name_only_present_originals(pg, project, store) == 0


def test_an_ingest_row_holding_the_lock_first_keeps_the_original(
    pg: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, lock_key, sha, key = _ingest_world(pg, tmp_path, monkeypatch)
    store = FileStore(tmp_path)
    store.keep(key)
    _front(monkeypatch, store)
    erase: list[asyncio.Task[None]] = []

    async def erase_arrives() -> None:
        erase.append(asyncio.create_task(_erase_files(pg, project, key, store)))
        done, _ = await asyncio.wait(erase, timeout=_HOLD_S)
        assert not done  # the erase waits on the original's lock the row transaction holds

    async def scenario() -> Any:
        async with asyncio.timeout(TIMEOUT_S):
            answer = await _ingest(project, lock_key, sha, key, before_commit=erase_arrives)
            await erase[0]
            return answer

    answer = asyncio.run(scenario())

    assert len(answer.stored) == 1
    assert store.forgotten == []
    assert _rows_name_only_present_originals(pg, project, store) == 1
