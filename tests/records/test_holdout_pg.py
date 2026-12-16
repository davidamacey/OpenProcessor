"""Holdout freezes in Postgres: one current row per project, the history kept, the load exact."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from _seed import make_project
from sqlalchemy.exc import IntegrityError

from src.db.repos.records import RecordNotFoundError, current_holdout_freeze, freeze_holdout
from src.db.session import async_session_factory, project_tx
from tests._fake_args import fake_as
from tests.records._holdout_rows import list_holdout_freezes


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


async def _freeze(project: uuid.UUID, who: str, count: int):
    async with async_session_factory()() as session, project_tx(session, project):
        return await freeze_holdout(
            session, project, source='manual', item_count=count, frozen_by=who
        )


@pytest.mark.asyncio
async def test_two_concurrent_freezes_leave_one_current_row_and_both_in_history(pg_env) -> None:
    project = make_project(pg_env, 'hold-race')
    await asyncio.gather(*(_freeze(project, f'u{i}', 10 + i) for i in range(4)))
    async with async_session_factory()() as session, project_tx(session, project):
        history = await list_holdout_freezes(session, project)
        current = await current_holdout_freeze(session, project)
    assert len(history) == 4
    assert [h.is_current for h in history].count(True) == 1
    assert current is not None
    assert current.id == next(h.id for h in history if h.is_current)


@pytest.mark.asyncio
async def test_a_new_freeze_demotes_the_previous_current_and_history_is_newest_first(
    pg_env,
) -> None:
    project = make_project(pg_env, 'hold-history')
    first = await _freeze(project, 'a', 5)
    second = await _freeze(project, 'b', 7)
    async with async_session_factory()() as session, project_tx(session, project):
        history = await list_holdout_freezes(session, project)
        current = await current_holdout_freeze(session, project)
    assert [h.id for h in history] == [second.id, first.id]
    assert current is not None
    assert current.id == second.id
    assert (current.item_count, current.frozen_by) == (7, 'b')


@pytest.mark.asyncio
async def test_a_freeze_that_is_not_current_leaves_the_current_row_alone(pg_env) -> None:
    project = make_project(pg_env, 'hold-import')
    curated = await _freeze(project, 'a', 5)
    async with async_session_factory()() as session, project_tx(session, project):
        await freeze_holdout(
            session, project, source='import:1', item_count=3, frozen_by='imp', make_current=False
        )
        current = await current_holdout_freeze(session, project)
        assert len(await list_holdout_freezes(session, project)) == 2
    assert current is not None
    assert current.id == curated.id


@pytest.mark.asyncio
async def test_a_freeze_for_a_missing_project_is_refused_and_writes_nothing(pg_env) -> None:
    ghost = uuid.uuid4()
    async with async_session_factory()() as session:
        with pytest.raises(RecordNotFoundError):
            async with project_tx(session, ghost):
                await freeze_holdout(session, ghost, source='manual', item_count=1, frozen_by='a')


@pytest.mark.asyncio
async def test_a_database_error_inside_the_freeze_rolls_it_back(pg_env) -> None:
    project = make_project(pg_env, 'hold-failclosed')
    await _freeze(project, 'a', 5)

    async def freeze_then_fail() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await freeze_holdout(session, project, source='manual', item_count=9, frozen_by='b')
            await freeze_holdout(
                session,
                project,
                source='manual',
                item_count=9,
                frozen_by=fake_as(str, None),
            )

    with pytest.raises(IntegrityError):
        await freeze_then_fail()
    async with async_session_factory()() as session, project_tx(session, project):
        current = await current_holdout_freeze(session, project)
        assert len(await list_holdout_freezes(session, project)) == 1
    assert current is not None
    assert current.item_count == 5
