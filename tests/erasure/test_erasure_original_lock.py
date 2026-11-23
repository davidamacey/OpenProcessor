"""An uploaded original leaves only under its lock, and only when no row names it any more.

Offline, with a fake session and front: per group of entries the file step locks the hashes, counts the
rows that still name each original, calls ``forget_originals`` for the unnamed ones while the lock is
held, and clears the group in the same transaction. A row recorded after the chunk's commit (a
re-upload of the same bytes) makes the count 1 and nothing is removed.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest

from src.db.repos.erasure import JobRow
from src.services.erasure import files


PROJECT_KEY = 7
SHA_A, SHA_B = 'aa' * 32, 'bb' * 32


def _key(sha: str) -> str:
    return f'store/projects/{PROJECT_KEY}/originals/{sha[:2]}/{sha}'


class World:
    """The fake database and front: what is locked, which rows name a hash, and the call order."""

    def __init__(self, named: dict[str, int]) -> None:
        self.named = named
        self.locked: set[str] = set()
        self.log: list[tuple[str, Any]] = []
        self.pending: list[str] = []

    @contextlib.asynccontextmanager
    async def transaction(self) -> Any:
        try:
            yield object()
        finally:
            self.log.append(('commit', sorted(self.locked)))
            self.locked.clear()

    async def lock(self, _session: Any, project_key: int, hexes: list[str]) -> None:
        assert project_key == PROJECT_KEY
        self.locked |= set(hexes)
        self.log.append(('lock', sorted(hexes)))

    async def count(self, _session: Any, _project: uuid.UUID, hexes: list[str]) -> dict[str, int]:
        assert all(isinstance(h, str) and len(h) == 64 for h in hexes)
        self.log.append(('count', sorted(hexes)))
        return {h: self.named.get(h, 0) for h in hexes}

    async def forget(self, project_key: int, keys: list[str]) -> int:
        assert project_key == PROJECT_KEY
        held = {k.rsplit('/', 1)[1] for k in keys} <= self.locked
        self.log.append(('forget', (sorted(keys), held)))
        return len(keys)

    async def clear(
        self, _session: Any, _p: uuid.UUID, _row: uuid.UUID, done: list[str], removed: int
    ) -> tuple[tuple[str, ...], dict[str, int]]:
        self.log.append(('clear', (sorted(done), removed)))
        self.pending = [e for e in self.pending if e not in done]
        return tuple(self.pending), {'files': removed}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    world = World({})
    session = contextlib.asynccontextmanager(_null_session)
    monkeypatch.setattr(files, 'async_session_factory', lambda: lambda: session())
    monkeypatch.setattr(files, 'project_tx', lambda _s, _p: world.transaction())
    monkeypatch.setattr(files, 'lock_original_hashes', world.lock)
    monkeypatch.setattr(files.repo, 'count_rows_naming_original', world.count)
    monkeypatch.setattr(files.repo, 'clear_pending', world.clear)
    front = type('Front', (), {'forget_originals': staticmethod(world.forget)})()
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: front)
    return world


async def _null_session() -> Any:
    yield object()


def _remove(world: World, *shas: str) -> None:
    entries = [f'original:{_key(s)}' for s in shas]
    world.pending = list(entries)
    project = type('P', (), {'id': uuid.uuid4(), 'lock_key': PROJECT_KEY, 'slug': 'cars'})()
    row = JobRow(uuid.uuid4(), project.id, 'running', {}, tuple(entries))
    asyncio.run(files.remove_pending(project, row))


def test_lock_then_count_then_call_then_clear_in_one_transaction(world: World) -> None:
    _remove(world, SHA_A, SHA_B)
    kinds = [k for k, _ in world.log]
    assert kinds == ['lock', 'count', 'forget', 'clear', 'commit']
    assert world.log[0][1] == [SHA_A, SHA_B]
    assert world.log[2][1] == ([_key(SHA_A), _key(SHA_B)], True)
    assert world.pending == []


def test_an_original_another_row_still_names_is_cleared_without_a_call(world: World) -> None:
    world.named = {SHA_A: 1}
    _remove(world, SHA_A, SHA_B)
    forgets = [v for k, v in world.log if k == 'forget']
    assert forgets == [([_key(SHA_B)], True)]
    assert (
        'clear',
        (sorted([f'original:{_key(SHA_A)}', f'original:{_key(SHA_B)}']), 1),
    ) in world.log


def test_a_reupload_recorded_after_the_chunk_commit_keeps_the_original(world: World) -> None:
    world.named = {SHA_A: 1}
    _remove(world, SHA_A)
    assert [k for k, _ in world.log] == ['lock', 'count', 'clear', 'commit']


def test_entries_go_in_groups_of_the_client_batch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files, 'GROUP', 1)
    _remove(world, SHA_A, SHA_B)
    assert [k for k, _ in world.log].count('commit') == 2
    assert [v for k, v in world.log if k == 'lock'] == [[SHA_A], [SHA_B]]


def test_an_entry_of_another_project_or_kind_is_refused() -> None:
    with pytest.raises(ValueError, match='not a pending file entry'):
        files.split_entries([f'original:store/projects/8/originals/aa/{SHA_A}'], PROJECT_KEY)
    with pytest.raises(ValueError, match='not a pending file entry'):
        files.split_entries(['thumbnail:x'], PROJECT_KEY)


# --- database --------------------------------------------------------------------------------------


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_photo_and_a_member_file_with_equal_bytes_keep_the_original_until_both_are_gone(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    import psycopg

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
    from _library_gf_seed import library_photos, library_project

    from src.services.erasure import runner

    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    project = library_project(pg, 'equal-bytes')
    sha = 'cd' * 32

    def job() -> uuid.UUID:
        job_id = uuid.uuid4()
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
                "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
                (job_id, project),
            )
        return job_id

    async def scenario() -> list[list[str]]:
        first, second = await library_photos(project, 2)
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            found = conn.execute(
                'SELECT lock_key FROM projects WHERE id = %s', (project,)
            ).fetchone()
            assert found is not None
            (lock_key,) = found
            key = f'store/projects/{lock_key}/originals/{sha[:2]}/{sha}'
            conn.execute(
                'UPDATE photos SET storage_key = %s, content_sha256 = %s WHERE photo_key = %s',
                (key, bytes.fromhex(sha), first),
            )
            conn.execute(
                'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes, '
                "content_sha256) VALUES (%s, %s, 'edited', %s, 10, %s)",
                (second, project, key, bytes.fromhex(sha)),
            )
        sent: list[list[str]] = []
        for photo in (first, second):
            await runner.erase_photos(
                job(), project, runner.PhotoKeys((photo,)), reach_copies=False
            )
            sent.append([k for c in client.forget_originals.await_args_list for k in c.args[1]])
        return [sent[0], sent[1], [key]]

    after_first, after_second, key = asyncio.run(scenario())
    assert after_first == []
    assert after_second == key
