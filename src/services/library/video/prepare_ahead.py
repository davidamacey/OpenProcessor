"""The prepare-ahead job (kind ``library_video_prepare_ahead``): make, before anyone asks, the versions of the videos
the app is about to show (INTERFACE D9), and nothing else.

What is about to be shown is listed by the :data:`SOURCES`: today's featured pick, the best highlights and the clips
of today's featured Live photos. A memory's clips (lane L-MV) join by appending a reader of the same shape to that
tuple; nothing else in this module changes. For each video a source lists the job makes

* the one version every browser plays (:func:`video_playback.universal_version`: a remux, or a transcode that
  tone-maps HDR to SDR), unless the file is as plain as that already;
* the silent hover preview;
* the storyboard of its scrubbing previews;

(a Live photo's clip gets only the first: it is itself the hover play, and it has no scrubber)

and skips whatever has a row already (ready or preparing). A failed version or storyboard is made again after a
growing wait, and at once when the scan stores other facts for the video; a failure the same file always repeats
waits for changed facts (``domain/prepare_retry``), so a broken file is not re-run every tick. A video in the locked folder or the trash is never listed
(``video_prepare_reads``). The pass is bounded: it stops after :data:`PER_TICK_CAP` starts, and it never starts a
version that would take the cache above 90 percent of ``OP_MEDIA_CACHE_MAX_GB`` (the bound travels in the job's
parameters, because the media workers have no ``.env``; the 10-minute tick is ``services/periodic/video_prepare.py``).
Every version is started through ``lifecycle.prepare``, the one lifecycle a request uses, so a version a person asks
for in the meantime joins the same row.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import video_prepare_reads as reads
from src.db.session import async_session_factory, project_tx
from src.domain import prepare_retry as retry
from src.domain.video_playback import universal_version
from src.domain.wire_ids import to_wire
from src.services.jobs.service import start_job
from src.services.library import settings as library_settings
from src.services.library.video import cache, lifecycle, storyboard_job
from src.services.projects.registry import get_project_registry


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

KIND: Final = 'library_video_prepare_ahead'
REQUESTER: Final = 'video_prepare'
#: The most preparations and storyboards one pass starts; the next tick goes on.
PER_TICK_CAP: Final = 20
#: Videos read from one source of one project per pass.
PER_SOURCE_LIMIT: Final = 50
#: The modes only the GPU encoder can make.
ENCODED: Final = frozenset({'transcode', 'preview'})

type Source = Callable[[AsyncSession, uuid.UUID, int], Awaitable[list[reads.Candidate]]]


async def todays_pick(
    session: AsyncSession, project: uuid.UUID, limit: int
) -> list[reads.Candidate]:
    """The videos among the photos the today card shows."""
    day = await library_settings.local_today(session, project)
    return await reads.todays_pick(session, project, day, limit)


async def best_highlights(
    session: AsyncSession, project: uuid.UUID, limit: int
) -> list[reads.Candidate]:
    """The videos whose highlight scored best."""
    return await reads.best_highlights(session, project, limit)


async def todays_live_clips(
    session: AsyncSession, project: uuid.UUID, limit: int
) -> list[reads.Candidate]:
    """The clips of the Live photos the today card shows, with the facts stored when each became a member."""
    day = await library_settings.local_today(session, project)
    return await reads.todays_live_clips(session, project, day, limit)


SOURCES: Final[tuple[Source, ...]] = (todays_pick, best_highlights, todays_live_clips)


@dataclass(frozen=True)
class Library:
    """A library project the pass acts on: its id, the integer its store folders are named by, its slug."""

    id: uuid.UUID
    key: int
    slug: str


@dataclass
class Budget:
    """What one pass may still start: a count and the bytes below 90 percent of the cache bound."""

    starts: int
    bytes: int

    def allows(self, nbytes: int) -> bool:
        return self.starts > 0 and nbytes <= self.bytes

    def take(self, nbytes: int) -> None:
        self.starts -= 1
        self.bytes -= nbytes


def missing_modes(candidate: reads.Candidate, *, encoder: bool) -> list[str]:
    """The modes to make for ``candidate``, the version everyone plays first: none for a file the scan could
    not read, none that has a row (a failed one is made again when ``prepare_retry`` says so), and no encoded mode
    when the server has no encoder."""
    if candidate.facts.container is None:
        return []
    universal = universal_version(candidate.facts)
    modes: list[str] = [] if universal == 'none' else [universal]
    if candidate.kind == 'video':
        modes.append('preview')
    digest = retry.facts_digest(candidate.facts)

    def wanted(mode: str) -> bool:
        failed = candidate.failed.get(mode)
        if failed is not None:
            return retry.playable_retry_due(
                attempts=failed.attempts,
                row_digest=failed.digest,
                digest=digest,
                failure=failed.failure,
                since_failure_s=failed.since_s,
            )
        return mode not in candidate.made

    return [m for m in modes if wanted(m) and (encoder or m not in ENCODED)]


async def start_storyboard(project: uuid.UUID, candidate: reads.Candidate, key: str) -> bool:
    """Queue the storyboard job of attempt ``key``; ``False`` when one is live or it was queued."""
    async with async_session_factory()() as session:
        try:
            started = await start_job(
                session,
                storyboard_job.KIND,
                project,
                params={'image_id': to_wire(candidate.image_id)},
                idempotency_key=key,
                requested_by=REQUESTER,
            )
        except RequestRejectedError as exc:
            if isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy':
                return False
            raise
    return started.created


async def _prepare_candidate(
    project: Library,
    candidate: reads.Candidate,
    budget: Budget,
    *,
    encoder: bool,
    cap_bytes: int,
    store: lifecycle.Store,
    clock: float,
    attempts: Mapping[str, retry.Attempt],
) -> int:
    """Start what ``candidate`` lacks while the budget allows; how many starts it made."""
    source = lifecycle.PlayableSource(candidate.photo_key, candidate.image_id, candidate.facts)
    started = 0
    for mode in missing_modes(candidate, encoder=encoder):
        expected = lifecycle.expected_bytes(candidate.facts, mode)
        if not budget.allows(expected):
            continue
        view = await lifecycle.prepare(
            async_session_factory(),
            project.id,
            source,
            mode,
            lifecycle.KIND_OF[mode],
            project_key=project.key,
            store=store,
            cap_bytes=cap_bytes,
        )
        if view.state == 'preparing' and not view.refused:
            budget.take(expected)
            started += 1
    if candidate.kind == 'video' and not candidate.storyboard_current and budget.starts > 0:
        key = retry.next_attempt(
            candidate.photo_key, retry.storyboard_digest(candidate.facts), attempts, clock
        )
        if key is not None and await start_storyboard(project.id, candidate, key):
            budget.take(0)
            started += 1
    return started


async def storyboard_attempts_of(
    session: AsyncSession, project: uuid.UUID, found: list[reads.Candidate]
) -> dict[str, retry.Attempt]:
    """The storyboard attempts of the videos in ``found`` that lack one, in one statement."""
    keys = [
        key
        for c in found
        if c.kind == 'video' and not c.storyboard_current
        for key in retry.attempt_keys(c.photo_key, retry.storyboard_digest(c.facts))
    ]
    if not keys:
        return {}
    return await reads.storyboard_attempts(session, project, storyboard_job.KIND, keys)


def library_projects() -> list[Library]:
    """The active, unpaused library projects the registry holds."""
    return [
        Library(p.id, p.lock_key, p.slug)
        for p in get_project_registry().active_projects()
        if p.kind == 'library'
        and p.paused_at is None
        and p.id is not None
        and p.lock_key is not None
    ]


async def prepare_ahead(
    *, cap_bytes: int, encoder: bool, clock: float, per_tick: int = PER_TICK_CAP
) -> dict[str, int]:
    """One pass over every library project; ``{project slug: starts}``.

    The registry names the projects; each project's sources are read in its own transaction, in the order of
    :data:`SOURCES`. The pass ends when the count or the bytes of the budget are used.
    """
    registry = get_project_registry()
    await registry.ensure_fresh()
    in_use = await cache.bytes_in_use(async_session_factory())
    budget = Budget(per_tick, int(cap_bytes * cache.TARGET_FRACTION) - in_use)
    store = build_rooted_store(storage_root_paths())
    done: dict[str, int] = {}
    for project in library_projects():
        done[project.slug] = 0
        for source in SOURCES:
            if budget.starts <= 0:
                return done
            async with async_session_factory()() as session, project_tx(session, project.id):
                found = await source(session, project.id, PER_SOURCE_LIMIT)
                attempts = await storyboard_attempts_of(session, project.id, found)
            for candidate in found:
                done[project.slug] += await _prepare_candidate(
                    project,
                    candidate,
                    budget,
                    encoder=encoder,
                    cap_bytes=cap_bytes,
                    store=store,
                    clock=clock,
                    attempts=attempts,
                )
    return done


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_prepare_ahead``."""
    started = await prepare_ahead(
        cap_bytes=int(ctx.params['cap_bytes']),
        encoder=ctx.params.get('transcode') == 'nvenc',
        clock=time.time(),
    )
    logger.info('video_prepare_ahead started=%s', started)
    return {'started': started}
