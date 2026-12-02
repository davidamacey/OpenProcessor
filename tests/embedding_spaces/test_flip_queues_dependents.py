"""A flip queues the cluster refresh, the near-duplicate re-score and the meanings build for its target."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest
from fixtures.job_rows import sql

from src.db.repos import embedding_spaces as repo
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.services.embedding_spaces import dependents
from src.services.embedding_spaces.dependents import queue_dependents
from src.services.jobs.service import Outbox
from tests.embedding_spaces._seed import make_project, promote
from tests.embedding_spaces.test_spaces import _default_primary, _ready


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


def kinds_of(pg, project) -> list[str]:
    rows = sql(pg, 'SELECT kind FROM jobs WHERE project_id = %s ORDER BY kind', project)
    return [r[0] for r in rows]


async def _queue(session: Any, project: Any, primary: Any) -> list[str]:
    """The dependents of ``primary`` in one transaction, then their messages."""
    outbox = Outbox()
    async with project_tx(session, project):
        queued = await queue_dependents(
            session, project, primary, requested_by='test', outbox=outbox, meanings_set=None
        )
    await outbox.send(session, project)
    return queued


async def _flip(project, target=Target.ITEM):
    async with async_session_factory()() as session:
        await _default_primary(session, project, target)
        row = await _ready(session, project, target=target)
        result = await promote(session, project, target=target, key=row.space_key, force=True)
        return await _queue(session, project, result.primary)


async def test_an_item_flip_queues_cluster_and_near_dup(
    pg, pg_env, catalog, job_env, producer, wakes
):
    project, _ = make_project(pg_env.conninfo('super'))
    assert await _flip(project) == ['cluster_run', 'near_dup_score']
    assert kinds_of(pg, project) == ['cluster_run', 'near_dup_score']


async def test_a_frame_flip_queues_near_dup_and_meanings(
    pg, pg_env, catalog, job_env, producer, wakes, monkeypatch
):
    project, _ = make_project(pg_env.conninfo('super'))
    started: list[Any] = []

    async def current(_session, _project_id, loaded):
        return loaded

    async def enqueue_build(session, project_id, cur, outbox):
        started.append((project_id, cur, outbox))
        return 'job'

    monkeypatch.setattr(dependents.meanings_status, 'current', current)
    monkeypatch.setattr(dependents, 'enqueue_meanings_build', enqueue_build)
    assert await _flip(project, Target.FRAME) == ['near_dup_score', 'library_meanings_build']
    assert [(p, cur) for p, cur, _o in started] == [(project, None)]


async def test_a_flip_with_no_dependents_queues_nothing(
    pg, pg_env, catalog, job_env, producer, wakes
):
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _default_primary(session, project)
        row = await _ready(session, project)
        text_space = replace(row, target=Target.ITEM_TEXT)
        assert await _queue(session, project, text_space) == []
    assert kinds_of(pg, project) == []


async def test_an_active_job_is_not_an_error(pg, pg_env, catalog, job_env, producer, wakes):
    project, _ = make_project(pg_env.conninfo('super'))
    await _flip(project)
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            primary = await repo.get_primary_space(session, project, Target.ITEM)
        assert await _queue(session, project, cast('Any', primary)) == []
    assert kinds_of(pg, project) == ['cluster_run', 'near_dup_score']
