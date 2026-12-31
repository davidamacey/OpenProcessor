"""``op.periodic.video_transcript``: the two-minute tick that starts the sweep of the OpenTranscribe connection, and
the sweep itself (job kind ``library_video_transcript_sweep``).

The sweep, in order, each duty bounded: probe the connection (settings, local address, readiness, a sign-in unless
a refusal is still waiting out its hour) and store what it found; then, only while connected and for each library
whose switch is on, ask about the files sent (and start the video's job for each that finished), start the videos
still to send (first a few of those OpenTranscribe had no free place for), and, once a day (``refresh``), read the week-old transcripts again. The files an erasure left in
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

from src.clients.opentranscribe import (
    DELETE_SCOPE,
    TranscribeBusyError,
    TranscribeError,
    TranscribeUnreachableError,
)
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


@dataclasses.dataclass
class _Leftovers:
    """The OpenTranscribe files of erased videos, summed over the libraries of one sweep."""

    left: int = 0
    refused: str | None = None
    """The code of a deletion OpenTranscribe refused."""


async def _erasure_leftovers(
    project: TickProject, client: OpenTranscribeClient, found: _Leftovers
) -> None:
    """Ask for the erasure of the OpenTranscribe files of erased videos that are still there. A token that may not
    delete is asked once per sweep, not once per file."""
    for row in await link.pending_transcript_rows(project.id):
        after = row
        if found.refused != DELETE_SCOPE:
            asked = await erasure_transcripts.remove_transcripts(project.id, row, client)
            after, found.refused = asked.row, asked.refused or found.refused
        found.left += len(erasure_transcripts.transcript_entries_of(after.pending_files))


async def _one_project(
    project: TickProject,
    client: OpenTranscribeClient,
    now: dt.datetime,
    deadline: float,
    refresh: bool,
    found: _Leftovers,
) -> None:
    with bind_project(project.record), system_actor('opentranscribe sweep'):
        await _erasure_leftovers(project, client, found)
        async with async_session_factory()() as session, project_tx(session, project.id):
            on = (await read_values(session, project.id)).video_transcript
        if on:
            await link.poll_waiting(project.id, client, now, deadline)
            await link.queue_held(project.id, now)
            await link.queue_unsent(project.id, now)
            if refresh:
                await link.queue_refreshes(project.id, now)


def _link_after(new: link.Link, found: _Leftovers, *, complete: bool) -> link.Link:
    """The link with what the sweep learned about the files of erased videos. A sweep that did not get through
    every library lowers no count and drops no refusal: what it did not read is unknown, not zero."""
    if complete:
        return dataclasses.replace(new, transcripts_left=found.left, code=found.refused)
    return dataclasses.replace(
        new, transcripts_left=max(found.left, new.transcripts_left), code=found.refused or new.code
    )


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
    found = _Leftovers()
    failed: list[str] = []
    cancelled = False
    try:
        deadline = clock() + SWEEP_POLL_BUDGET_S
        projects = [
            p for p in await asyncio.to_thread(read_tick_projects) if p.record.kind == 'library'
        ]
        for project in projects:
            if cancelled := ctx.cancelled():
                break
            try:
                await _one_project(project, client, now, deadline, refresh, found)
            except _PROJECT_ERRORS as exc:
                logger.warning(
                    'opentranscribe_sweep_project_failed project=%s error=%s',
                    project.slug,
                    type(exc).__name__,
                )
                failed.append(project.slug)
                if isinstance(exc, TranscribeUnreachableError) and not isinstance(
                    exc, TranscribeBusyError
                ):
                    break  # the server is lost: no later library sends it anything in this sweep
    finally:
        await client.aclose()
    after = _link_after(new, found, complete=not failed and not cancelled)
    if after != new:
        await link.write_link(after)
    return {
        'link': new.state,
        'transcripts_left': after.transcripts_left,
        'failed_projects': failed,
    }


async def run_sweep(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_transcript_sweep``."""
    return await sweep(ctx, refresh=str(ctx.params.get('refresh')) == 'true')
