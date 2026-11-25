"""The memories build as a job: ``library_memories_build``, started by the nightly tick and by
``POST {L}/memories/build``.

Both do nothing while the library setting ``memories_enabled`` is off (the tick starts no job, the route
refuses with 409 ``memories_disabled``, and a job that starts anyway returns at once). The build is sliced
per memory kind: each slice commits whole memories, so a job that is killed or paused (``ctx.cancelled()``)
and started again finds what it made already stored, matched by subject, and goes on with the next.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.db.session import async_session_factory, project_tx
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import settings as library_settings
from src.services.library.meanings import document
from src.services.library.memories.builder import KindResult, build_kind
from src.services.library.memories.candidates import PRODUCERS
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_create import MemoryKind
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_memories_build'
JOB_LABEL: Final = 'Make memories'


async def memories_enabled(session: AsyncSession, project: uuid.UUID) -> bool:
    """The library setting ``memories_enabled`` (the session is not inside ``project_tx``)."""
    async with project_tx(session, project):
        return (await library_settings.read_values(session, project)).memories_enabled


async def start_build(
    session: AsyncSession, project: uuid.UUID, kinds: list[MemoryKind] | None
) -> str:
    """Queue the build for ``kinds`` (all the producers' kinds when ``None``); the job id.

    Raises:
        RequestRejectedError: 409 ``memories_disabled`` while the library's memories are off, 409
            ``job_busy`` while a build runs, 422 for a kind no producer makes.
    """
    if not await memories_enabled(session, project):
        raise rejection(
            409, 'memories_disabled', 'memories are switched off in the library settings'
        )
    known = [kind for kind, _producer in PRODUCERS]
    unknown = sorted(set(kinds or ()) - set(known))
    if unknown:
        raise rejection(
            422, 'validation_failed', f'no memories are built for the kind {unknown[0]}'
        )
    started = await start_job(
        session, JOB_KIND, project, params={'kinds': kinds or known}, requested_by='api'
    )
    return str(started.job.id)


async def run_memories_job(ctx: JobContext) -> dict[str, Any]:
    """``library_memories_build``: one slice per kind in :data:`PRODUCERS` order."""
    wanted = set(ctx.params.get('kinds') or [kind for kind, _producer in PRODUCERS])
    totals: dict[str, Any] = {'created': 0, 'rebuilt': 0, 'kinds': []}
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session:
            if not await memories_enabled(session, project):
                return {**totals, 'skipped': 'memories_disabled'}
        loaded = await document.load_set()
        slices = [(kind, producer) for kind, producer in PRODUCERS if kind in wanted]
        for done, (kind, producer) in enumerate(slices):
            if ctx.cancelled():
                break
            result: KindResult = await build_kind(
                project,
                kind,
                producer,
                loaded=loaded,
                now=dt.datetime.now(dt.UTC),
                cancelled=ctx.cancelled,
            )
            totals['created'] += result.created
            totals['rebuilt'] += result.rebuilt
            totals['kinds'].append(kind)
            await ctx.progress(done + 1, len(slices), 'memories', totals)
    return totals
