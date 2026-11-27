"""A person's writes on a memory's lifecycle: "Finish now" (a draft becomes ready at once) and "Refresh"
(a saved memory takes the photos that arrived since it was built).

``memory_details.ready_at`` and ``stage`` are not claims: the generator writes them, and so does
:func:`finish_now` for the person's click, which beside ``seen_at`` is the only other write to that row.
The generator never clears ``ready_at``. A refresh is the job ``library_memory_refresh``: it runs the build's
own plan, finish and write for the one memory (:func:`~src.services.library.memories.builder.refresh_one`),
so everything a rebuild keeps of a person's edits is kept; it shares the exclusive group of the build, so
the two never run together.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import library_memory_views as views, library_memory_writes as writes
from src.db.session import async_session_factory, project_tx
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library.meanings import document
from src.services.library.memories import builder, detail
from src.services.library.memories.candidates import PRODUCERS
from src.services.library.memories.job import memories_enabled
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_create import Memory
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_memory_refresh'
JOB_LABEL: Final = 'Refresh a memory'


async def finish_now(session: AsyncSession, project: uuid.UUID, memory_id: str) -> Memory:
    """``POST {L}/memories/{memory_id}/ready``: the memory is ready now (a memory that already was keeps its
    ``ready_at``), and the memory is served.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an unknown id or another library's.
    """
    try:
        wanted = uuid.UUID(memory_id)
    except ValueError as exc:
        raise detail.not_found(memory_id) from exc
    async with project_tx(session, project):
        row = await views.memory_row(session, project, wanted)
        if row is None:
            raise detail.not_found(memory_id)
        await writes.mark_ready(session, project, row.entity_key, dt.datetime.now(dt.UTC))
    return await detail.get_memory(session, project, memory_id)


async def start(session: AsyncSession, project: uuid.UUID, memory_id: str) -> str:
    """``POST {L}/memories/{memory_id}/refresh``: queue the refresh of one memory; the job id.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an unknown memory; 409 ``memories_disabled`` while the
            library's memories are off; 409 ``invalid_transition`` when no candidate of the library
            makes it any more (a memory made from a person's words has none); 409 ``job_busy`` while a
            build or another refresh runs.
    """
    try:
        wanted = uuid.UUID(memory_id)
    except ValueError as exc:
        raise detail.not_found(memory_id) from exc
    async with project_tx(session, project):
        row = await views.memory_row(session, project, wanted)
    if row is None:
        raise detail.not_found(memory_id)
    if not await memories_enabled(session, project):
        raise rejection(
            409, 'memories_disabled', 'memories are switched off in the library settings'
        )
    subject = row.reasons.get('subject') if isinstance(row.reasons, dict) else None
    producer = dict(PRODUCERS).get(row.kind)
    if (
        producer is None
        or subject is None
        or not await builder.has_candidate(project, producer, subject, dt.datetime.now(dt.UTC))
    ):
        raise rejection(
            409,
            'invalid_transition',
            'the library no longer makes this memory from its photos, so there is nothing to refresh it from; '
            'it keeps what it holds',
        )
    started = await start_job(
        session,
        JOB_KIND,
        project,
        params={'kind': row.kind, 'subject': subject},
        requested_by='api',
    )
    return str(started.job.id)


async def run_refresh_job(ctx: JobContext) -> dict[str, Any]:
    """``library_memory_refresh``: the one memory of ``params`` (its kind and subject), rebuilt as the build
    would; ``refreshed`` is 0 when its candidate went away between the click and the job."""
    kind, subject = str(ctx.params['kind']), str(ctx.params['subject'])
    producer = dict(PRODUCERS).get(kind)
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session:
            if producer is None or not await memories_enabled(session, project):
                return {'refreshed': 0, 'skipped': 'not_refreshable'}
        done = await builder.refresh_one(
            project,
            kind,
            producer,
            subject,
            loaded=await document.load_set(),
            now=dt.datetime.now(dt.UTC),
        )
    return {'refreshed': int(done), 'skipped': None if done else 'candidate_gone'}
