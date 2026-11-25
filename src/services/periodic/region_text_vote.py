"""``op.periodic.region_text_vote``: start the vote once a burst of readings has settled.

The re-read job sets the project's ``region_text_vote_marker`` to ``{"dirty": true}`` when it has
queued items (:func:`src.services.curation.region_text_vote.mark_votes_stale`), which also moves the
row's ``updated_at``; a vote started by hand (``POST region_text/vote``) needs no marker. A marker still untouched for :data:`SETTLE_S` means the burst is over, so this tick
starts ``region_text_vote``. The job is the singleton of its exclusive group per project: a start
while one is live answers ``job_busy`` and waits for the next tick, and the idempotency key carries
the marker revision, so a message delivered twice starts one job. A project with no marker, or one
the last vote cleared, starts nothing; the job clears the marker only when no reading arrived while
it ran.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from src.config.advisory_locks import REGION_TEXT_VOTE_SWEEP
from src.db.repos.records import get_project_state
from src.db.session import async_session_factory, project_tx
from src.services.curation.region_text_vote import MARKER_KEY
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


if TYPE_CHECKING:
    from typing import Any

KIND = 'region_text_vote'
SETTLE_S = 30
TASK = 'op.periodic.region_text_vote'


def settled(value: Any, updated_at: dt.datetime, *, now: dt.datetime) -> bool:
    """``True`` when the marker says readings are waiting and none arrived in the last
    :data:`SETTLE_S` seconds."""
    if not isinstance(value, dict) or value.get('dirty') is not True:
        return False
    return (now - updated_at) >= dt.timedelta(seconds=SETTLE_S)


async def tick(*, now: dt.datetime | None = None) -> TickReport:
    at = now or dt.datetime.now(dt.UTC)

    async def one(project: TickProject) -> None:
        async with async_session_factory()() as session, project_tx(session, project.id):
            marker = await get_project_state(session, project.id, MARKER_KEY)
        if marker is None or not settled(marker.value, marker.updated_at, now=at):
            return
        await start_job_or_busy(project.id, KIND, f'{KIND}:{project.slug}:{marker.revision}')

    return await for_each_project(REGION_TEXT_VOTE_SWEEP, one, task=TASK)
