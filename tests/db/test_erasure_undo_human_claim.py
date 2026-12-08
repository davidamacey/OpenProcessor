"""An import undo's erase of its photos against a person labelling one of them, on two connections.

Database tests (``-m db``). The undo picks the photos only the import holds in the page's
transaction and erases them after the commit (``undo._walk``); a person can label one in between.
The erase chunk locks the photos ``FOR UPDATE`` and checks again, under that lock, which of them
another import, a combine or a live human claim holds; a human act takes the photo lock
(``photo_locks.lock_photos``, ``FOR NO KEY UPDATE``) before it writes its claim. So a label written
before the chunk's lock keeps its photo, and an act that waits on the chunk finds the photo gone and
writes nothing. The act is played on its own connection with exactly those statements.
"""

from __future__ import annotations

import asyncio
import json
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


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    return client


def _world(pg: Any) -> tuple[uuid.UUID, uuid.UUID, list[int]]:
    """Two photos an import created and nothing else holds (the state after the undo's page)."""
    import psycopg
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, 'undo-claim')
    photos = asyncio.run(library_photos(project, 2))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((import_id,),) = conn.execute(
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'src', 'yolo', '[]', '{}') RETURNING id",
            (project,),
        ).fetchall()
        for n, key in enumerate(photos):
            conn.execute(
                'INSERT INTO dataset_import_images (import_id, image_key, photo_key, status, detail) '
                "VALUES (%s, %s, %s, 'written', %s)",
                (import_id, f'img-{n}', key, json.dumps({'image_created': True})),
            )
    return project, import_id, photos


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


def _label(conn: Any, project: uuid.UUID, photo: int) -> int:
    """A person's act on one photo: the photo lock, then the human claim when the photo is still
    there; the photos it found (0: erased meanwhile)."""
    found = conn.execute(
        'SELECT photo_key FROM photos WHERE photo_key = %s FOR NO KEY UPDATE', (photo,)
    ).fetchall()
    if found:
        conn.execute(
            'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload) '
            """VALUES (%s, 'human', 'api', 'favourite_set', 'photo', %s, '{"value": true}')""",
            (project, photo),
        )
    return len(found)


def _erase(pg: Any, project: uuid.UUID, import_id: uuid.UUID, keys: list[int]) -> Any:
    job = _job(pg, project)

    async def scenario() -> Any:
        async with asyncio.timeout(TIMEOUT_S):
            return await runner.erase_photos(
                job, project, runner.ImportPhotos(tuple(keys), import_id), reach_copies=False
            )

    return asyncio.run(scenario())


def _left(pg: Any, project: uuid.UUID) -> list[tuple[int, int]]:
    """``(photo_key, live human claims)`` of every photo left in the project."""
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return [
            (int(k), int(n))
            for k, n in conn.execute(
                'SELECT p.photo_key, count(c.claim_id) FROM photos p '
                "LEFT JOIN claims c ON c.photo_key = p.photo_key AND c.actor_kind = 'human' "
                'WHERE p.project_id = %s GROUP BY p.photo_key ORDER BY p.photo_key',
                (project,),
            ).fetchall()
        ]


def test_a_label_between_the_page_commit_and_the_erase_keeps_its_photo(
    pg: Any, front: MagicMock
) -> None:
    import psycopg

    project, import_id, photos = _world(pg)
    with psycopg.connect(pg.conninfo('super')) as conn:
        assert _label(conn, project, photos[0]) == 1
        conn.commit()

    result = _erase(pg, project, import_id, photos)

    assert result.n_photos == 1
    assert _left(pg, project) == [(photos[0], 1)]


def test_a_label_holding_the_photo_lock_makes_the_erase_wait_and_keep_the_photo(
    pg: Any, front: MagicMock
) -> None:
    import psycopg

    project, import_id, photos = _world(pg)
    conn = psycopg.connect(pg.conninfo('super'))
    assert _label(conn, project, photos[0]) == 1  # holds the photo lock and the claim, uncommitted
    timer = threading.Timer(1.0, conn.commit)
    timer.start()
    try:
        result = _erase(pg, project, import_id, photos)
    finally:
        timer.join(TIMEOUT_S)
        conn.close()

    assert result.n_photos == 1
    assert _left(pg, project) == [(photos[0], 1)]


def test_an_erase_holding_its_locks_makes_the_label_wait_and_find_nothing(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    project, import_id, photos = _world(pg)
    found: list[int | BaseException] = []

    def act() -> None:
        try:
            with psycopg.connect(pg.conninfo('super')) as conn:
                conn.execute("SET lock_timeout = '60s'")
                found.append(_label(conn, project, photos[0]))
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
    result = _erase(pg, project, import_id, photos)
    worker.join(TIMEOUT_S)

    assert result.n_photos == 2
    assert found == [0]
    assert _left(pg, project) == []
