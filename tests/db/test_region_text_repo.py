"""The region text repository against a real PostgreSQL: open runs and their scope."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
import pytest_asyncio
from _research_seed import make_profile, make_project
from sqlalchemy.exc import IntegrityError

from src.db.engine import dispose_engines
from src.db.repos import region_text as repo
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


@pytest_asyncio.fixture
async def repo_env(pg_env):
    """``pg_env`` plus an awaited engine disposal, so no pool outlives its event loop."""
    yield
    await dispose_engines()


@pytest.fixture
def world(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        a = make_project(conn, f'rtr-{uuid.uuid4().hex[:8]}')
        b = make_project(conn, f'rtr-{uuid.uuid4().hex[:8]}')
        return {'a': a, 'b': b, 'profile': make_profile(conn, a, 'region_profile')}


async def _tx(project, fn, *args, **kw):
    async with async_session_factory()() as session, project_tx(session, project):
        return await fn(session, project, *args, **kw)


async def _open(project, **kw):
    kw = {'trigger': 'region_pass', 'reader': 'rec', 'reader_version': 'v1', 'created_by': 't'} | kw
    return await _tx(project, repo.open_run, **kw)


async def test_a_second_open_pass_for_one_configuration_is_a_unique_violation(
    repo_env: None, world
) -> None:
    profile = world['profile']
    first = await _open(world['a'], profile=profile)
    with pytest.raises(IntegrityError, match='uq_region_text_runs_open_pass'):
        await _open(world['a'], profile=profile)
    await _open(world['a'], profile=profile, reader_version='v2')
    await _open(world['a'], profile=profile, trigger='reread')
    assert await _tx(world['a'], repo.finish_run, first, {'boxes_read': 3}) is True
    assert await _tx(world['a'], repo.finish_run, first, {}) is False
    await _open(world['a'], profile=profile)


async def test_finish_run_is_scoped_to_its_project(repo_env: None, world) -> None:
    run = await _open(world['a'])
    assert await _tx(world['b'], repo.finish_run, run, {}) is False
    assert await _tx(world['a'], repo.finish_run, run, {}) is True
