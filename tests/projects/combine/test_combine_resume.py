"""Interrupt, cancel, lease loss and resume of a combine on the record (needs PostgreSQL 18)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import sql

from src.services.projects.combine import execute

from .record_job import fold
from .scenario import MAPPING, SOURCES, build
from .world import run_job


if TYPE_CHECKING:
    from .world import RecordWorld

pytestmark = pytest.mark.db


def renamed(request: Any, slug: str) -> Any:
    return request.model_copy(update={'target': request.target.model_copy(update={'slug': slug})})


def _claims(world: RecordWorld, slug: str) -> int:
    return sql(
        world.pg, 'SELECT count(*) FROM claims WHERE project_id = %s', world.records[slug].id
    )[0][0]


def _same_result(world: RecordWorld, slug: str, reference: str) -> None:
    """The target holds what a one-pass run of the same combine made: items, photos, claims."""
    assert fold(world, slug) == fold(world, reference)
    assert world.snapshot(slug)['photos'] == world.snapshot(reference)['photos']
    assert _claims(world, slug) == _claims(world, reference)  # nothing was written twice


@pytest.mark.asyncio
async def test_cancel_after_a_chunk_settles_the_target_and_a_new_attempt_resumes_from_the_checkpoint(
    record_world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = record_world
    await build(world)
    monkeypatch.setenv('OP_COMBINE_PAGE_SIZE', '2')
    request = world.request(SOURCES, MAPPING)
    real = execute.record_copy.copy_page
    calls: list[int] = []

    async def counting(ctx: Any, source_index: int, page: Any) -> Any:
        calls.append(len(page.photos))
        return await real(ctx, source_index, page)

    monkeypatch.setattr(execute.record_copy, 'copy_page', counting)
    reference = await run_job(world, renamed(request, 'reference'))
    assert reference.status == 'completed', reference.error
    pages = len(calls)
    assert pages > 2
    calls.clear()
    world.settled.clear()

    run = await run_job(world, request, cancel_after=1)
    assert run.status == 'cancelled'
    assert world.settled == [False]  # cancel is terminal: the target is failed, not left building
    assert 0 < len(fold(world, 'combined')) < len(fold(world, 'reference'))

    # The reaper resumes an interrupted job under the same id with the checkpoint it wrote.
    world.settled.clear()
    resumed = await run_job(world, request, resume=run)
    assert resumed.status == 'completed', resumed.error
    _same_result(world, 'combined', 'reference')
    assert len(calls) == pages  # the finished chunk was not redone
    for report in (resumed.report, reference.report):
        report.pop('freeze_record')  # a row id: one per run
    assert resumed.report == reference.report


@pytest.mark.asyncio
async def test_an_error_mid_chunk_resumes_to_the_same_result(
    record_world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = record_world
    await build(world)
    monkeypatch.setenv('OP_COMBINE_PAGE_SIZE', '2')
    request = world.request(SOURCES, MAPPING)
    reference = await run_job(world, renamed(request, 'reference'))
    assert reference.status == 'completed', reference.error
    world.settled.clear()

    # the worker dies after the second page committed and before its checkpoint was written (a page has two:
    # what it is about to place, then that it is written)
    run = await run_job(world, request, kill_at=4)
    assert run.status == 'failed'
    assert world.settled[-1] is False
    assert len(fold(world, 'combined')) > 0

    resumed = await run_job(world, request, resume=run)
    assert resumed.status == 'completed', resumed.error
    _same_result(world, 'combined', 'reference')


@pytest.mark.asyncio
async def test_resume_uses_the_persisted_plan_not_a_fresh_one(record_world: RecordWorld) -> None:
    world = record_world
    await build(world)
    run = await run_job(world, world.request(SOURCES, MAPPING))
    plan = execute.load_plan(run.params, run.document)
    assert plan.mapping.target_classes == ['car', 'truck']
    assert plan.mapping.per_source['cars-b']['sedan'].class_name == 'car'
    assert plan.images_total == 6
    assert plan.request.target.slug == 'combined'


@pytest.mark.asyncio
async def test_a_run_that_lost_its_lease_writes_nothing_more(record_world: RecordWorld) -> None:
    world = record_world
    await build(world)
    run = await run_job(world, world.request(SOURCES, MAPPING), lease_lost=True)
    assert run.result is None
    assert fold(world, 'combined') == {}
    assert world.settled == []  # the successor settles the target
