"""An act on a photo of an erase chunk and the chunk itself, in both orders: no deadlock.

Database tests (``-m db``). A human act (``apply()``) locks its photos ``FOR NO KEY UPDATE`` (rank 5)
and then their items (rank 6); the erase chunk locks its photos ``FOR UPDATE`` and then their items,
in the same order (15a section 7), so either one waits for the other and both end. The act is
played on its own connection with exactly those locks, held open across the other side.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.erasure import files, runner


sys.path.insert(0, str(Path(__file__).resolve().parent))

TIMEOUT_S = 120
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'broker')]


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


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    return client


def _world(pg: Any) -> tuple[uuid.UUID, list[int]]:
    import psycopg
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, 'erase-locks')
    photos = asyncio.run(library_photos(project, 2))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for key in photos:
            conn.execute(
                'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s)',
                (project, key, uuid.uuid4()),
            )
    return project, photos


def _act_locks(conn: Any, photo: int) -> int:
    """The locks of an act on one photo, in its order; the photos it found (0: erased meanwhile)."""
    found = conn.execute(
        'SELECT photo_key FROM photos WHERE photo_key = %s FOR NO KEY UPDATE', (photo,)
    ).fetchall()
    conn.execute(
        'SELECT item_key FROM items WHERE photo_key = %s ORDER BY item_key FOR UPDATE', (photo,)
    )
    return len(found)


def _erase(pg: Any, project: uuid.UUID, keys: list[int]) -> runner.ErasureResult:
    job = _job(pg, project)

    async def scenario() -> runner.ErasureResult:
        async with asyncio.timeout(TIMEOUT_S):
            return await runner.erase_photos(
                job, project, runner.PhotoKeys(tuple(keys)), reach_copies=False
            )

    return asyncio.run(scenario())


def test_an_act_holding_its_locks_first_makes_the_chunk_wait(pg: Any, front: MagicMock) -> None:
    import psycopg

    project, photos = _world(pg)
    conn = psycopg.connect(pg.conninfo('super'))
    assert _act_locks(conn, photos[0]) == 1
    timer = threading.Timer(1.0, conn.commit)
    timer.start()
    try:
        result = _erase(pg, project, photos)
    finally:
        timer.join(TIMEOUT_S)
        conn.close()

    assert (result.n_photos, result.n_items) == (2, 2)


def test_a_chunk_holding_its_locks_first_makes_the_act_wait_and_find_nothing(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    project, photos = _world(pg)
    found: list[int | BaseException] = []

    def act() -> None:
        try:
            with psycopg.connect(pg.conninfo('super')) as conn:
                conn.execute("SET lock_timeout = '60s'")
                found.append(_act_locks(conn, photos[0]))
                conn.commit()
        except psycopg.Error as exc:
            found.append(exc)

    worker = threading.Thread(target=act)
    original = runner.lock_items

    async def lock_items_then_act(session: Any, keys: Any) -> Any:
        locked = await original(session, keys)  # the chunk holds its photos and items
        worker.start()
        return locked

    monkeypatch.setattr(runner, 'lock_items', lock_items_then_act)
    result = _erase(pg, project, photos)
    worker.join(TIMEOUT_S)

    assert (result.n_photos, result.n_items) == (2, 2)
    assert found == [0]
