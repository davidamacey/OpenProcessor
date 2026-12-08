"""Which videos to analyse next, and how many, so that the engines stay busy and never drown (chapter 14).

One tick (``services/periodic/video_dispatch.py``) reads every video engine's ``Status``, works out how many
analysis jobs it may queue (the engines' slots and a small waiting room, less the jobs of the kind already
queued or running), and queues them in the owner's order: the newest registered videos first while they are
fresh (registered within 24 hours, so a new upload never waits behind a backlog), then the backlog by capture
time, newest first, one project at a time in turn so no library starves another. A refused video (ledger
``failed``) is never listed; with analysis off or no engine ready nothing is queued.
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field
from itertools import takewhile
from typing import TYPE_CHECKING, Final

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import video_dispatch_reads as reads
from src.db.session import async_session_factory, project_tx
from src.domain.video_analysis import ANALYSIS_VERSION
from src.domain.video_words import backlog_words
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_running import VideoBacklog
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.video_engine import ReplicaStatus
    from src.services.periodic.runner import TickProject

logger = get_logger(__name__)

KIND: Final = 'library_video_analyse'
REQUESTER: Final = 'video_dispatch'
#: Videos queued ahead of an engine's slots, so a slot that frees is taken at once.
WAITING_ROOM: Final = 2
SLOT_S: Final = 60


def capacity(statuses: Iterable[ReplicaStatus]) -> int:
    """The analysis jobs the ready engines can hold: their slots and the waiting room of each."""
    return sum(s.status.slots_total + WAITING_ROOM for s in statuses if s.usable and s.status)


@dataclass
class _Walk:
    """One project's place in the order: the fresh videos first, then the backlog; a page held back."""

    project: TickProject
    live: set[str]
    fresh_before: int = 1 << 62
    fresh_done: bool = False
    taken: dt.datetime | None = reads.NEVER
    key: int = 1 << 62
    backlog_done: bool = False
    page: list[tuple[reads.Waiting, str]] = field(default_factory=list)
    offered: set[int] = field(default_factory=set)

    async def next(self, now: dt.datetime) -> tuple[reads.Waiting, str] | None:
        """The next video to queue and its priority, or ``None`` when the project has no more. A video added
        today is fresh and, with a capture date, in the backlog too: it is offered once, as fresh."""
        while True:
            while not self.page:
                if not await self._fill(now):
                    return None
            waiting, priority = self.page.pop(0)
            if waiting.photo_key not in self.offered:
                self.offered.add(waiting.photo_key)
                return waiting, priority

    async def _fill(self, now: dt.datetime) -> bool:
        """Read the next page into ``page``; ``False`` when the project has nothing more to offer."""
        async with async_session_factory()() as session, project_tx(session, self.project.id):
            while not self.fresh_done:
                rows = await reads.fresh_page(session, self.project.id, self.fresh_before)
                if not rows:
                    self.fresh_done = True
                    break
                self.fresh_before = rows[-1].photo_key
                fresh = list(
                    takewhile(lambda r: now - _aware(r.created_at) <= reads.FRESH_WITHIN, rows)
                )
                self.fresh_done = len(fresh) < len(
                    rows
                )  # the page reached a video older than a day
                self.page = [(r, 'fresh') for r in fresh if to_wire(r.image_id) not in self.live]
                if self.page:
                    return True
            return await self._fill_backlog(session)

    async def _fill_backlog(self, session: AsyncSession) -> bool:
        rows: list[reads.Waiting] = []
        while not self.backlog_done and not rows:
            if self.taken is not None:
                rows = await reads.backlog_page(session, self.project.id, self.taken, self.key)
                if rows:
                    self.taken, self.key = rows[-1].taken_local, rows[-1].photo_key
                else:
                    self.taken, self.key = (
                        None,
                        1 << 62,
                    )  # the dated videos are done: the undated follow
                continue
            rows = await reads.undated_page(session, self.project.id, self.key)
            if rows:
                self.key = rows[-1].photo_key
            else:
                self.backlog_done = True
        self.page = [(r, 'backlog') for r in rows if to_wire(r.image_id) not in self.live]
        return bool(rows)


def _aware(moment: dt.datetime) -> dt.datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=dt.UTC)


async def _start(project: uuid.UUID, waiting: reads.Waiting, priority: str, slot: int) -> bool:
    """Queue the analysis of one video; ``False`` when its job is live (a stale read)."""
    async with async_session_factory()() as session:
        try:
            await start_job(
                session,
                KIND,
                project,
                params={'image_id': to_wire(waiting.image_id), 'priority': priority},
                idempotency_key=f'video-analyse:{waiting.photo_key}:{ANALYSIS_VERSION}:{slot}',
                requested_by=REQUESTER,
            )
        except RequestRejectedError as exc:
            # job_busy: its job is live. idempotency_key_reused: this slot already queued it, under the other
            # priority; either way it is queued, and one video never stops the tick for the rest.
            if isinstance(exc.detail, dict) and exc.detail.get('error') in (
                'job_busy',
                'idempotency_key_reused',
            ):
                return False
            raise
    return True


async def dispatch(
    statuses: Sequence[ReplicaStatus],
    projects: Sequence[TickProject],
    *,
    now: dt.datetime | None = None,
    clock: float | None = None,
) -> dict[str, int]:
    """Queue the next videos; ``{project slug: queued}``. At most the engines' capacity less the jobs live."""
    now = now or dt.datetime.now(dt.UTC)
    slot = int((time.time() if clock is None else clock) // SLOT_S)
    walks: list[_Walk] = []
    live_total = 0
    for project in projects:
        async with async_session_factory()() as session, project_tx(session, project.id):
            live = await reads.live_images(session, project.id)
        live_total += len(live)
        walks.append(_Walk(project, live))
    budget = capacity(statuses) - live_total
    queued = {p.slug: 0 for p in projects}
    while budget > 0 and walks:
        for walk in list(walks):
            found = await walk.next(now)
            if found is None:
                walks.remove(walk)
                continue
            waiting, priority = found
            if await _start(walk.project.id, waiting, priority, slot):
                queued[walk.project.slug] += 1
                budget -= 1
            if budget == 0:
                break
    return queued


async def video_backlog(session: AsyncSession, project: uuid.UUID) -> VideoBacklog | None:
    """How far the analysis of the library's videos has got, for the jobs page; ``None`` when no video waits.

    The time left is the videos waiting at the rate of the analysis jobs that finished in the last hour (a
    media-seconds rate would hold the same number: every finished job is one whole video); ``None`` while no job
    has finished in that hour.
    """
    found = await reads.counts(session, project)
    if found.pending == 0:
        return None
    finished = (await reads.rate(session, project)).finished
    eta = round(found.pending * 3600 / finished) if finished else None
    return VideoBacklog(
        videos_done=found.total - found.pending,
        videos_total=found.total,
        eta_s=eta,
        words=backlog_words(found.total - found.pending, found.total, eta),
    )
