"""The library statistics: a snapshot a job computes, and the two routes over it.

``run_statistics_job`` (job kind ``library_statistics``, one at a time per library by its exclusive group)
counts the shown photos and their capture years from the timeline's own tallies (``sum_timeline_now``, so
there is no second count of them; a video is a photo row, so the shown videos are taken out of the photo count),
the videos, the photos with a motion file (live photos) and with a raw file
(raw pairs), the bytes of the originals the product kept and of those read from watched folders (every stored
photo, the trash included: the bytes are on disk; the videos' bytes are counted apart), and the photos added per day of the last 365 days (days
with none are left out). It also measures the storage bars (``storage_use``). It writes one ``library_statistics`` row.

``GET {L}/statistics`` reads that row by its primary key and never counts; before the first run every
figure is 0 and ``computed_at`` is null. ``POST {L}/statistics/refresh`` starts the job, or answers the job
that is already running. A request never computes.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from typing import TYPE_CHECKING, Any, Final

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_statistics as repo
from src.db.session import project_tx
from src.domain.tallies import UNDATED_BUCKET
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_running import LibraryStatistics, StatisticsDay
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import settings, storage_use


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_statistics'
JOB_LABEL: Final = 'Library statistics'
NOT_YET: Final = (
    'Count your library to see how many photos and videos it holds and how much space they take.'
)
COMPUTED: Final = 'Computed on {day}.'


def years_of(months: list[tuple[dt.date, int]]) -> dict[str, int]:
    """Photos per capture year from the month tallies; the no-date bucket belongs to no year."""
    years: Counter[str] = Counter()
    for month, n in months:
        if month != UNDATED_BUCKET and n > 0:
            years[str(month.year)] += n
    return dict(sorted(years.items()))


async def timeline_figures(session: AsyncSession, project: uuid.UUID) -> dict[str, Any]:
    """The photo count and the photos per capture year, read from the timeline's own tallies (the very
    counts the library summary and its sidebar serve). The snapshot is nightly; these two are read at each
    request so the statistics never disagree with the sidebar."""
    months = await repo.shown_photos_per_month(session, project)
    shown_videos = await repo.shown_video_count(session, project)
    return {
        'n_photos': sum(n for _month, n in months) - shown_videos,
        'photos_by_year': years_of(months),
    }


async def compute(
    session: AsyncSession, project: uuid.UUID, now: dt.datetime | None = None
) -> dict[str, Any]:
    """The snapshot body of one library, in the caller's project transaction."""
    at = dt.datetime.now(dt.UTC) if now is None else now
    bytes_of = await repo.photo_bytes(session, project)
    roles = await repo.file_roles(session, project)
    videos = await repo.video_totals(session, project)
    values = await settings.read_values(session, project)
    days = await repo.added_per_day(session, project, at, values.time_zone)
    return {
        **await timeline_figures(session, project),
        'n_videos': videos.n,
        'n_live_photos': roles.live,
        'n_raw_pairs': roles.raw_pairs,
        'bytes_uploaded': bytes_of.uploaded,
        'bytes_on_folders': bytes_of.folders,
        'bytes_videos': videos.bytes,
        'days': [{'day': day.isoformat(), 'photos': n} for day, n in days],
    }


async def run_statistics_job(ctx: JobContext) -> dict[str, Any]:
    """``library_statistics``: count and replace the library's snapshot.

    The walk of the store (``storage_use``) runs on the blocking pool between two sessions, so no session is
    held while it reads a disk or a bucket."""
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            body = await compute(session, project)
            inputs = await storage_use.read_inputs(session, project)
        body['storage'] = await storage_use.measure_in_thread(inputs)
        async with ctx.session() as session:
            await repo.write_snapshot(session, project, body)
    return {'n_photos': body['n_photos'], 'n_videos': body['n_videos']}


def figures_of(body: dict[str, Any]) -> dict[str, Any]:
    """The snapshot's counts and sums: every part of the body but the storage bars (``GET {L}/storage``)."""
    return {key: value for key, value in body.items() if key != 'storage'}


async def get_statistics(session: AsyncSession, project: uuid.UUID) -> LibraryStatistics:
    """``GET {L}/statistics``: the last snapshot with its time, or the served "not computed yet" state."""
    async with project_tx(session, project):
        snapshot = await repo.read_snapshot(session, project)
        live = await timeline_figures(session, project) if snapshot is not None else {}
    if snapshot is None:
        return LibraryStatistics(
            computed_at=None,
            n_photos=0,
            n_videos=0,
            n_live_photos=0,
            n_raw_pairs=0,
            bytes_uploaded=0,
            bytes_on_folders=0,
            bytes_videos=0,
            photos_by_year={},
            days=[],
            sentence=NOT_YET,
        )
    computed = snapshot.computed_at.astimezone(dt.UTC)
    figures = {**figures_of(snapshot.body), **live}
    body = {**figures, 'days': [StatisticsDay(**d) for d in figures['days']]}
    return LibraryStatistics(
        computed_at=computed.isoformat().replace('+00:00', 'Z'),
        sentence=COMPUTED.format(day=computed.date().isoformat()),
        **body,
    )


async def start_refresh(session: AsyncSession, project: uuid.UUID) -> JobRefWire:
    """``POST {L}/statistics/refresh``: start the job; while one runs, answer that job instead."""
    try:
        started = await start_job(session, JOB_KIND, project, params={}, requested_by='api')
    except RequestRejectedError as exc:
        active = exc.detail.get('active_job_id') if isinstance(exc.detail, dict) else None
        busy = isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'
        if not busy or not active:
            raise
        return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(active), label=JOB_LABEL)
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)
