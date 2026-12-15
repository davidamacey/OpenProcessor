"""``clear_stage_off`` deletes exactly the ``stage_off`` ledger rows of the named kind and photos (database tier,
pending the wave run).

The ingest of a stored photo calls it after the stage ran on that photo (``ingest_index``): the row that said the
stage was off must go, and nothing else may. A row of another kind, another state or reason, another photo or
another project stays.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _storage_seed import analyser
from fixtures.job_rows import make_project

from src.db.repos.analysers import clear_stage_off
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _photo(conn: Any, project: uuid.UUID) -> int:
    return conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, frame, '
        "decode_route, source, media_kind) VALUES (%s, gen_random_uuid(), decode(repeat('00', 16), 'hex'), "
        "%s, 10, 640, 480, 1, 'gpu', 'test', 'photo') RETURNING photo_key",
        (project, f'p/{uuid.uuid4().hex}'),
    ).fetchone()[0]


def _row(
    conn: Any, project: uuid.UUID, photo: int, kind: str, state: str, reason: str | None
) -> None:
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason) '
        'VALUES (%s, %s, %s, %s, %s, %s)',
        (photo, project, kind, analyser(conn), state, reason),
    )


def _left(conn: Any, project: uuid.UUID) -> set[tuple[int, str]]:
    return {
        (r[0], r[1])
        for r in conn.execute(
            'SELECT photo_key, kind FROM analysis_ledger WHERE project_id = %s', (project,)
        )
    }


@pytest.mark.asyncio
async def test_only_the_stage_off_rows_of_the_kind_and_photos_named_go(pg, pg_env) -> None:
    project, neighbour = make_project(pg), make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        named, failed, other_photo = (_photo(conn, project) for _ in range(3))
        theirs = _photo(conn, neighbour)
        _row(conn, project, named, 'detector', 'skipped', 'stage_off')
        _row(conn, project, named, 'signals', 'skipped', 'stage_off')  # another kind
        _row(conn, project, failed, 'detector', 'failed', None)  # another state
        _row(conn, project, other_photo, 'detector', 'skipped', 'stage_off')  # a photo not named
        _row(conn, neighbour, theirs, 'detector', 'skipped', 'stage_off')  # another project

    async with async_session_factory()() as session, project_tx(session, project):
        deleted = await clear_stage_off(session, project, [named, failed, named], 'detector')

    assert deleted == 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert _left(conn, project) == {
            (named, 'signals'),
            (failed, 'detector'),
            (other_photo, 'detector'),
        }
        assert _left(conn, neighbour) == {(theirs, 'detector')}
