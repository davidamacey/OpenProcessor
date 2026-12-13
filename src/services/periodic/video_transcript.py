"""``op.periodic.video_transcript``: the two-minute tick that starts the sweep of the OpenTranscribe connection, and
the sweep itself (job kind ``library_video_transcript_sweep``).

The sweep, in order, each duty bounded: probe the connection (settings, local address, readiness, a sign-in unless
a refusal is still waiting out its hour) and store what it found; then, only while connected and for each library
whose switch is on, ask about the files sent (and start the video's job for each that finished), start the videos
still to send, and, once a day (``refresh``), read the week-old transcripts again. The files an erasure left in
OpenTranscribe are deleted for every library, switch or not, because the video is already gone. A job never waits
for OpenTranscribe: nothing here sleeps.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import logging
import time
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.exc import SQLAlchemyError

from src.clients.opentranscribe import TranscribeError
from src.config.advisory_locks import LIBRARY_VIDEO_TRANSCRIPT
from src.config.opentranscribe import TranscribeSettings
from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory, project_tx, system_actor
from src.domain.video_transcript import SWEEP_POLL_BUDGET_S
from src.services.erasure import transcripts as erasure_transcripts
from src.services.library.settings import read_values
from src.services.library.video import transcript_link as link
from src.services.periodic.runner import read_tick_projects, start_job_or_busy, tick_lock


if TYPE_CHECKING:
    from src.clients.opentranscribe import OpenTranscribeClient
    from src.services.periodic.runner import TickProject
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

TICK_SLOT_S: Final = 120
"""The beat's interval: a tick delivered twice in one slot starts one sweep."""
_PROJECT_ERRORS: Final = (SQLAlchemyError, RequestRejectedError, OSError, TranscribeError)


async def _start(refresh: bool) -> bool:
    settings = TranscribeSettings.from_env()
    if not settings.configured:
        return False
    async with tick_lock(LIBRARY_VIDEO_TRANSCRIPT) as held:
        if not held:
            return False
        now = dt.datetime.now(dt.UTC)
        slot = f'{now.date().isoformat()}' if refresh else str(int(now.timestamp()) // TICK_SLOT_S)
        key = f'{link.SWEEP_KIND}:{"refresh" if refresh else "poll"}:{slot}'
        return await start_job_or_busy(
            None, link.SWEEP_KIND, key, params={'refresh': 'true' if refresh else 'false'}
        )


async def tick() -> bool:
    """Start the sweep; ``False`` when OpenTranscribe is not configured, another tick holds the lock or a sweep
    is already live."""
    return await _start(refresh=False)


async def daily_tick() -> bool:
    """Start the sweep that also reads the week-old transcripts again."""
    return await _start(refresh=True)


async def _erasure_leftovers(project: TickProject, client: OpenTranscribeClient) -> int:
    """Delete the OpenTranscribe files of erased videos that an earlier erasure could not; the files still left."""
    left = 0
    for row in await link.pending_transcript_rows(project.id):
        after = await erasure_transcripts.remove_transcripts(project.id, row, client)
        left += len(erasure_transcripts.transcript_entries_of(after.pending_files))
    return left


async def _one_project(
    project: TickProject,
    client: OpenTranscribeClient,
    now: dt.datetime,
    deadline: float,
    refresh: bool,
) -> int:
    with bind_project(project.record), system_actor('opentranscribe sweep'):
        left = await _erasure_leftovers(project, client)
        async with async_session_factory()() as session, project_tx(session, project.id):
            on = (await read_values(session, project.id)).video_transcript
        if on:
            await link.poll_waiting(project.id, client, now, deadline)
            await link.queue_unsent(project.id, now)
            if refresh:
                await link.queue_refreshes(project.id, now)
    return left


async def sweep(ctx: Any, *, refresh: bool, clock: Any = time.monotonic) -> dict[str, Any]:
    """One sweep; what it found."""
    settings = TranscribeSettings.from_env()
    now = dt.datetime.now(dt.UTC)
    old = await link.read_link()
    new, client = await link.probe(settings, old, now)
    if new is not old and link.should_write(old, new, now):
        await link.write_link(new)
    if client is None:
        return {'link': new.state, 'code': new.code}
    left = 0
    failed: list[str] = []
    try:
        deadline = clock() + SWEEP_POLL_BUDGET_S
        projects = [
            p for p in await asyncio.to_thread(read_tick_projects) if p.record.kind == 'library'
        ]
        for project in projects:
            if ctx.cancelled():
                break
            try:
                left += await _one_project(project, client, now, deadline, refresh)
            except _PROJECT_ERRORS as exc:
                logger.warning(
                    'opentranscribe_sweep_project_failed project=%s error=%s',
                    project.slug,
                    type(exc).__name__,
                )
                failed.append(project.slug)
    finally:
        await client.aclose()
    if left != new.transcripts_left:
        await link.write_link(dataclasses.replace(new, transcripts_left=left))
    return {'link': new.state, 'transcripts_left': left, 'failed_projects': failed}


async def run_sweep(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_transcript_sweep``."""
    return await sweep(ctx, refresh=str(ctx.params.get('refresh')) == 'true')
