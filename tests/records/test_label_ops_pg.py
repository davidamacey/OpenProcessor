"""Label-operation records in Postgres: status and params, listing, pruning, a preallocated id."""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
from _seed import make_project

from src.db.repos.records import (
    RecordNotFoundError,
    create_label_operation,
    get_label_operation,
    list_label_operations,
    new_label_operation_id,
    prune_label_operations,
    save_label_operation,
)
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


async def _create(
    project: uuid.UUID, *, kind: str = 'label', status: str | None = None, by: str = 'alice'
):
    async with async_session_factory()() as session, project_tx(session, project):
        op = await create_label_operation(
            session, project, kind=kind, created_by=by, params={'class_name': 'car'}
        )
        if status is not None:
            await save_label_operation(session, project, op.id, status=status, params=op.params)
        return op


@pytest.mark.asyncio
async def test_status_and_params_round_trip_and_an_unknown_op_is_refused(pg_env) -> None:
    project = make_project(pg_env, 'ops-status')
    op = await _create(project)
    undone = dt.datetime(2026, 3, 4, tzinfo=dt.UTC)
    async with async_session_factory()() as session, project_tx(session, project):
        await save_label_operation(
            session, project, op.id, status='undone', params={'undo_passes': [1]}, undone_at=undone
        )
        row = await get_label_operation(session, project, op.id)
    assert row is not None
    assert (row.status, row.params, row.undone_at) == ('undone', {'undo_passes': [1]}, undone)
    async with async_session_factory()() as session:
        with pytest.raises(RecordNotFoundError):
            async with project_tx(session, project):
                await save_label_operation(
                    session, project, uuid.uuid4(), status='written', params={}
                )
        with pytest.raises(ValueError, match='unknown label operation status'):
            await save_label_operation(session, project, op.id, status='gone', params={})


@pytest.mark.asyncio
async def test_listing_is_newest_first_with_a_cursor_and_scoped_to_the_project(pg_env) -> None:
    project, other = make_project(pg_env, 'ops-list'), make_project(pg_env, 'ops-list-other')
    ids = [(await _create(project)).id for _ in range(5)]
    await _create(other)
    async with async_session_factory()() as session, project_tx(session, project):
        page = await list_label_operations(session, project, limit=3)
        rest = await list_label_operations(session, project, limit=3, after=page[-1].id)
    assert [o.id for o in page + rest] == list(reversed(ids))
    assert {o.project_id for o in page + rest} == {project}


@pytest.mark.asyncio
async def test_pruning_keeps_the_newest_and_never_deletes_a_writing_op(pg_env) -> None:
    project = make_project(pg_env, 'ops-prune')
    writing = await _create(project)
    done = [(await _create(project, status='written')).id for _ in range(4)]
    async with async_session_factory()() as session, project_tx(session, project):
        deleted = await prune_label_operations(
            session, project, keep=2, single_keep=2, single_writers=('human:label_crop',)
        )
        left = {o.id for o in await list_label_operations(session, project, limit=10)}
    assert deleted == 2
    assert left == {writing.id, *done[2:]}


@pytest.mark.asyncio
async def test_pruning_counts_single_writes_apart_from_bulk_operations(pg_env) -> None:
    project = make_project(pg_env, 'ops-prune-groups')
    bulk = [(await _create(project, status='written')).id for _ in range(2)]
    singles = [
        (await _create(project, status='written', by='human:label_crop')).id for _ in range(5)
    ]
    async with async_session_factory()() as session, project_tx(session, project):
        deleted = await prune_label_operations(
            session, project, keep=2, single_keep=3, single_writers=('human:label_crop',)
        )
        left = {o.id for o in await list_label_operations(session, project, limit=20)}
    assert deleted == 2
    assert left == {*bulk, *singles[2:]}, 'the single writes did not evict a bulk operation'


@pytest.mark.asyncio
async def test_a_preallocated_id_is_the_id_of_the_created_op(pg_env) -> None:
    project = make_project(pg_env, 'ops-preid')
    async with async_session_factory()() as session, project_tx(session, project):
        op_id = await new_label_operation_id(session)
        op = await create_label_operation(
            session, project, kind='label', created_by='a', params={}, op_id=op_id
        )
    assert op.id == op_id
