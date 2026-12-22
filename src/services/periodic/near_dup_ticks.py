"""``op.periodic.near_dup_rescore`` and ``op.periodic.near_dup_full_build``.

Writers mark members stale (``enqueue_pending``); the rescore tick turns pending rows into an
incremental ``near_dup_rescore`` job per project and level, so grouping is never done at request
time. A level that was never built has nothing to rescore and is left to its first full build.
The weekly build is a full ``near_dup_score`` of the image level (the item level follows it) to
bound the drift an incremental path accumulates; a library without a build of this ISO week is asked for
one each day, so a failed or cancelled build is retried the next day. Both start jobs of an exclusive group, so a level
with a job in flight answers ``job_busy`` and is skipped until the next tick; the idempotency key
carries the time slot, so a message delivered twice starts one job.
"""

from __future__ import annotations

import datetime as dt
import time

from src.config.advisory_locks import NEAR_DUP_RESCORE
from src.config.projects import CORE_SLUG
from src.db.repos import near_dup as repo
from src.db.repos.photos import photo_added_since
from src.db.session import async_session_factory, project_tx
from src.domain import near_dup as rules
from src.services.near_duplicates import profiles
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


RESCORE_SLOT_S = 30
CORE_BUILD_GAP_S = 600
"""The built-in library's image level is rebuilt at most this often while photos keep arriving."""


async def _has_profile(project: TickProject) -> bool:
    async with async_session_factory()() as session, project_tx(session, project.id):
        return await profiles.has_active_profile(session, project.id)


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
        due = [level for level, pending in await _built_levels(project, rules.LEVELS) if pending]
        if not due or not await _has_profile(project):
            return
        for level in due:
            key = f'near_dup_rescore:{project.id}:{level}:{slot}'
            await start_job_or_busy(project.id, 'near_dup_rescore', key, params={'level': level})

    return await for_each_project(NEAR_DUP_RESCORE, one, task='op.periodic.near_dup_rescore')


async def _image_run_started(project: TickProject) -> dt.datetime | None:
    """When the current image-level run began; ``None`` when the level was never built."""
    async with async_session_factory()() as session, project_tx(session, project.id):
        run = await repo.current_run(session, project.id, 'image')
    return None if run is None else run.started_at


async def full_build_tick(*, today: dt.date | None = None) -> TickReport:
    day = today or dt.datetime.now(dt.UTC).date()
    week_start = day - dt.timedelta(days=day.weekday())

    async def one(project: TickProject) -> None:
        started = await _image_run_started(project)
        if started is None or started.astimezone(dt.UTC).date() >= week_start:
            return
        if not await _has_profile(project):
            return
        key = f'near_dup_full_build:{project.id}:{day.isoformat()}'
        await start_job_or_busy(project.id, 'near_dup_score', key, params={'level': 'image'})

    return await for_each_project(NEAR_DUP_RESCORE, one, task='op.periodic.near_dup_full_build')
