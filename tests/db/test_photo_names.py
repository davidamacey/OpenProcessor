"""The two names of a photo, read by key for the research exports (lane S6b)."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest

from src.db.repos.photos import photo_names
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]


def _names(keys: list[int], project: uuid.UUID) -> dict[int, tuple[str | None, str]]:
    async def run() -> dict[int, tuple[str | None, str]]:
        async with async_session_factory()() as session, project_tx(session, project):
            return await photo_names(session, project, keys)

    return asyncio.run(run())


def test_a_photo_is_named_by_its_client_identifier_and_its_storage_key(
    pg: PgDatabase, search_world: World
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT photo_key, source_identifier, storage_key FROM photos '
            'WHERE project_id = %s ORDER BY photo_key LIMIT 3',
            (search_world.project,),
        ).fetchall()
        assert len(rows) == 3
        conn.execute(
            'UPDATE photos SET source_identifier = %s WHERE photo_key = %s',
            ('/d/named.jpg', rows[0][0]),
        )
        conn.execute(
            'UPDATE photos SET source_identifier = NULL WHERE photo_key = %s', (rows[1][0],)
        )
    got = _names([r[0] for r in rows] + [10**12], search_world.project)
    assert got[rows[0][0]] == ('/d/named.jpg', rows[0][2])
    assert got[rows[1][0]] == (None, rows[1][2])
    assert 10**12 not in got
    assert sorted(got) == sorted(r[0] for r in rows)


def test_another_projects_photos_are_not_named(pg: PgDatabase, search_world: World) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s LIMIT 1', (search_world.project,)
        ).fetchone()
    assert key is not None
    assert _names([key[0]], uuid.uuid4()) == {}
