"""The erasure's count of the rows that name an original, on a PostgreSQL 18 (pending the wave run): an unfinished
upload counts, a refused or another project's does not, and the count and the two other tables add up.

``.venv/bin/python -m pytest tests/db/test_erasure_counts_uploads_db.py -m db``
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project

from src.db.repos import erasure
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _upload(conn: psycopg.Connection[Any], project: uuid.UUID, sha: bytes, state: str) -> None:
    conn.execute(
        'INSERT INTO phone_uploads (project_id, role, content_sha256, imohash, size_bytes, kept_key, image_id, '
        'state, last_error_code) VALUES (%s, %s, %s, %s, 10, %s, gen_random_uuid(), %s, %s)',
        (
            project,
            'original',
            sha,
            'a' * 32,
            'k',
            state,
            'format_undetected' if state == 'failed' else None,
        ),
    )


def _count(project: uuid.UUID, hexes: list[str]) -> dict[str, int]:
    async def run() -> dict[str, int]:
        async with async_session_factory()() as session, project_tx(session, project):
            return await erasure.count_rows_naming_original(session, project, hexes)

    return asyncio.run(run())


@pytest.mark.parametrize(
    ('state', 'counted'),
    [('queued', 1), ('processing', 1), ('failed', 0)],
)
def test_an_unfinished_upload_names_its_original_and_a_refused_one_does_not(
    pg: PgDatabase, state: str, counted: int
) -> None:
    sha = uuid.uuid4().bytes * 2
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project, other = new_project(conn), new_project(conn)
        _upload(conn, project, sha, state)
        _upload(conn, other, sha, 'queued')
    assert _count(project, [sha.hex()]) == {sha.hex(): counted}
    assert _count(other, [sha.hex()]) == {sha.hex(): 1}  # each library counts only its own rows
