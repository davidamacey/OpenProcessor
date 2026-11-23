"""``op.periodic.near_dup_rescore``, ``op.periodic.near_dup_full_build`` and
``op.periodic.near_dup_core_group``.

Writers mark members stale (``enqueue_pending``); the rescore tick turns pending rows into an
incremental ``near_dup_rescore`` job per project and level, so grouping is never done at request
time. A level that was never built has nothing to rescore and is left to its first full build.
The weekly tick starts a full ``near_dup_score`` of the image level (the item level follows it) to
bound the drift an incremental path accumulates. Both start jobs of an exclusive group, so a level
with a job in flight answers ``job_busy`` and is skipped until the next tick; the idempotency key
carries the time slot, so a message delivered twice starts one job.

The core tick does the rescore tick's work for the core global index, which has no project:
it starts the single ``near_dup_core_group`` job when core pending rows exist.
"""

from __future__ import annotations

import datetime as dt
import time

from src.config.advisory_locks import NEAR_DUP_CORE, NEAR_DUP_RESCORE
from src.config.projects import CORE_SLUG
from src.db.repos import near_dup as repo
from src.db.repos.photos import photo_added_since
from src.db.session import async_session_factory, deployment_tx, project_tx
from src.domain import near_dup as rules
from src.services.near_duplicates import profiles
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
    tick_lock,
)


RESCORE_SLOT_S = 30
CORE_BUILD_GAP_S = 600
"""The built-in library's image level is rebuilt at most this often while photos keep arriving."""


async def _has_profile(project: TickProject) -> bool:
    async with async_session_factory()() as session, project_tx(session, project.id):
        try:
            await profiles.active_profile(session, project.id)
        except profiles.NoActiveProfileError:
            return False
    return True


async def _built_levels(project: TickProject, levels: tuple[str, ...]) -> list[tuple[str, int]]:
    """``(level, pending rows)`` for each level that has a current run."""
    async with async_session_factory()() as session, project_tx(session, project.id):
        built = [
            level
            for level in levels
            if await repo.current_run(session, project.id, level) is not None
        ]
        return [(level, await repo.pending_count(session, project.id, level)) for level in built]


async def _core_image_due(project: TickProject, now: float) -> bool:
    """Whether the built-in library needs an image-level run: it has none, or photos were stored
    since the current run began and that run is older than :data:`CORE_BUILD_GAP_S`. Nobody starts
    this library's run by hand, so the tick does (``/query/duplicates`` reads it)."""
    async with async_session_factory()() as session, project_tx(session, project.id):
        run = await repo.current_run(session, project.id, 'image')
        if run is None:
            return True
        age = now - run.started_at.timestamp()
        return age >= CORE_BUILD_GAP_S and await photo_added_since(session, project.id, int(age))


async def rescore_tick(*, now: float | None = None) -> TickReport:
    clock = now if now is not None else time.time()
    slot = int(clock // RESCORE_SLOT_S)

    async def one(project: TickProject) -> None:
        if project.slug == CORE_SLUG:
            if await _has_profile(project) and await _core_image_due(project, clock):
                key = f'near_dup_core_build:{project.id}:{slot}'
                await start_job_or_busy(
                    project.id, 'near_dup_score', key, params={'level': 'image'}
                )
            return
        due = [
            level
            for level, pending in await _built_levels(project, rules.PROJECT_LEVELS)
            if pending
        ]
        if not due or not await _has_profile(project):
            return
        for level in due:
            key = f'near_dup_rescore:{project.id}:{level}:{slot}'
            await start_job_or_busy(project.id, 'near_dup_rescore', key, params={'level': level})

    return await for_each_project(NEAR_DUP_RESCORE, one, task='op.periodic.near_dup_rescore')


async def full_build_tick(*, today: dt.date | None = None) -> TickReport:
    year, week, _ = (today or dt.datetime.now(dt.UTC).date()).isocalendar()

    async def one(project: TickProject) -> None:
        if not await _built_levels(project, ('image',)) or not await _has_profile(project):
            return
        key = f'near_dup_full_build:{project.id}:{year}-W{week:02d}'
        await start_job_or_busy(project.id, 'near_dup_score', key, params={'level': 'image'})

    return await for_each_project(NEAR_DUP_RESCORE, one, task='op.periodic.near_dup_full_build')


async def core_group_tick(*, now: float | None = None) -> TickReport:
    """Start ``near_dup_core_group`` when core pending rows exist and no job of its group is live."""
    slot = int((now if now is not None else time.time()) // RESCORE_SLOT_S)
    report = TickReport()
    async with tick_lock(NEAR_DUP_CORE) as held:
        if not held:
            report.skipped_busy.append('core')
            return report
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'core pending count'),
        ):
            pending = await repo.pending_count(session, None, rules.CORE)
        if pending and not await start_job_or_busy(
            None, 'near_dup_core_group', f'near_dup_core_group:{slot}'
        ):
            report.skipped_busy.append('core')
            return report
        report.done.append('core')
    return report
