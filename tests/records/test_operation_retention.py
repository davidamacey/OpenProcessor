"""Retention of the library's operations apart from labelling's (open_operation, pruning families)."""

from __future__ import annotations

import uuid

import pytest
from _seed import make_project
from sqlalchemy import func, select

from src.db.models.datasets import LabelOperation
from src.db.repos.records import create_label_operation, save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain.library_operations import (
    IMPORT_WRITER_PREFIX,
    LIBRARY_BULK_OPS_KEEP,
    LIBRARY_OPERATION_KINDS,
    MACHINE_WRITER_CAPS,
    RULE_WRITER_PREFIX,
    rule_writer,
)
from src.services.record.human import LIBRARY_ONE_WRITER, LIBRARY_WRITER, open_operation


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


async def _open(project: uuid.UUID, kind: str, by: str, *, finish: bool = True) -> uuid.UUID:
    async with async_session_factory()() as session, project_tx(session, project):
        op = await open_operation(session, project, kind=kind, created_by=by, params={})
        if finish:
            await save_label_operation(session, project, op, status='written', params={})
        return op


async def _count(project: uuid.UUID, *, library: bool) -> int:
    cond = LabelOperation.kind.in_(LIBRARY_OPERATION_KINDS)
    async with async_session_factory()() as session, project_tx(session, project):
        return int(
            (
                await session.execute(
                    select(func.count())
                    .select_from(LabelOperation)
                    .where(LabelOperation.project_id == project, cond if library else ~cond)
                )
            ).scalar_one()
        )


@pytest.mark.asyncio
async def test_a_library_multi_photo_operation_survives_labelling_batches(pg_env) -> None:
    project = make_project(pg_env, 'ret-bulk')
    archive = await _open(project, 'trash', LIBRARY_WRITER)
    for _ in range(300):
        await _open(project, 'batch_label', 'alice')
    async with async_session_factory()() as session, project_tx(session, project):
        kept = await session.get(LabelOperation, archive)
    assert kept is not None, 'a labelling batch evicted a library operation'
    assert await _count(project, library=False) == 200


@pytest.mark.asyncio
async def test_hearts_and_batches_prune_only_their_own_family(pg_env) -> None:
    project = make_project(pg_env, 'ret-family')
    for _ in range(250):
        await _open(project, 'annotate', LIBRARY_ONE_WRITER)
    for _ in range(250):
        await _open(project, 'label', 'human:label_crop')
    assert await _count(project, library=True) == 250, 'labelling pruned library operations'
    assert await _count(project, library=False) == 250


@pytest.mark.asyncio
async def test_a_writing_operation_is_never_pruned(pg_env) -> None:
    project = make_project(pg_env, 'ret-writing')
    writing = await _open(project, 'annotate', LIBRARY_WRITER, finish=False)
    async with async_session_factory()() as session, project_tx(session, project):
        for _ in range(LIBRARY_BULK_OPS_KEEP + 5):
            op = await create_label_operation(
                session, project, kind='trash', created_by=LIBRARY_WRITER, params={}
            )
            await save_label_operation(session, project, op.id, status='written', params={})
    await _open(project, 'trash', LIBRARY_WRITER)
    async with async_session_factory()() as session, project_tx(session, project):
        assert await session.get(LabelOperation, writing) is not None
    assert await _count(project, library=True) == LIBRARY_BULK_OPS_KEEP + 1


@pytest.mark.asyncio
async def test_rule_runs_and_import_batches_never_evict_a_persons_bulk_act(pg_env) -> None:
    """A rule's runs and an import's batches are capped by their own families (audit B3): 1,001 runs of one
    rule and 2,001 import batches leave the person's 10,000-photo trash undoable, and each family keeps its cap."""
    project = make_project(pg_env, 'ret-machine')
    trash = await _open(project, 'trash', LIBRARY_WRITER)
    rule = rule_writer(str(uuid.uuid4()))
    for _ in range(MACHINE_WRITER_CAPS[RULE_WRITER_PREFIX] + 1):
        await _open(project, 'automation_run', rule)
    for _ in range(MACHINE_WRITER_CAPS[IMPORT_WRITER_PREFIX] + 1):
        await _open(project, 'library_import', 'import:takeout')
    async with async_session_factory()() as session, project_tx(session, project):
        assert await session.get(LabelOperation, trash) is not None, 'a machine writer evicted it'
    assert await _count(project, library=True) == 1 + sum(MACHINE_WRITER_CAPS.values())
