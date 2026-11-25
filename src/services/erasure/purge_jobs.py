"""Run a purge of every project through the job queue and wait for it, for the two command-line scripts.

One ``library_erasure`` job per project that still holds the data (the subject ``faces_all`` or
``text_all``), started in turn; each is polled until it ends or the wait is over. The jobs are the
runner's: chunked, resumable, audited with counts only. The queue's workers must be running.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

from src.db.repos import erasure_purges
from src.db.session import async_session_factory, deployment_tx
from src.domain import job_states as js
from src.services.jobs.service import start_job
from src.services.jobs.status import get_job


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.schemas.jobs import JobView

KIND = 'library_erasure'
REQUESTER = 'purge_cli'
POLL_S = 2.0


class PurgeFailedError(RuntimeError):
    """A purge job ended without completing, or did not end within the wait."""


async def _projects(find: Callable[..., Awaitable[list[uuid.UUID]]]) -> list[uuid.UUID]:
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'find the projects that hold the data a purge removes'),
    ):
        return sorted(await find(session))


async def wait_for(project: uuid.UUID, job_id: uuid.UUID, deadline: float) -> JobView:
    """Poll the job every ``POLL_S`` until it ends; ``deadline`` is a point on the event loop's clock."""
    loop = asyncio.get_running_loop()
    while True:
        async with async_session_factory()() as session:
            view = await get_job(session, job_id, project=project)
        if view.status in js.TERMINAL:
            return view
        if loop.time() >= deadline:
            msg = f'job {job_id} is still {view.status}; are the library workers running?'
            raise PurgeFailedError(msg)
        await asyncio.sleep(POLL_S)


async def purge_everywhere(
    subject: str, find: Callable[..., Awaitable[list[uuid.UUID]]], *, wait_s: float
) -> dict[str, int]:
    """Erase ``subject`` in every project ``find`` lists; the numbers of all jobs, summed."""
    deadline = asyncio.get_running_loop().time() + wait_s
    totals: dict[str, int] = {}
    for project in await _projects(find):
        async with async_session_factory()() as session:
            started = await start_job(
                session, KIND, project, params={'subject': subject}, requested_by=REQUESTER
            )
        view = await wait_for(project, started.job.id, deadline)
        if view.status != js.COMPLETED:
            msg = f'job {view.id} ended {view.status}: {view.error_message or "no message"}'
            raise PurgeFailedError(msg)
        for name, n in (view.result or {}).items():
            totals[name] = totals.get(name, 0) + int(n)
    return totals


async def purge_faces(*, wait_s: float) -> dict[str, int]:
    return await purge_everywhere('faces_all', erasure_purges.projects_with_faces, wait_s=wait_s)


async def purge_text(*, wait_s: float) -> dict[str, int]:
    return await purge_everywhere('text_all', erasure_purges.projects_with_text, wait_s=wait_s)


async def stored_text_line_count() -> int:
    """The text lines of every project (for the dry run of the text purge)."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'count the stored text lines of every project'),
    ):
        return await erasure_purges.text_line_count(session)
