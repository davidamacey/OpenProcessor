"""The metadata report: which cameras the library has and where each photo's time came from.

The report is a stored result. The job ``library_metadata_report`` (exclusive per project) groups the
capture rows of the project in one transaction (:mod:`src.db.repos.library_report`) and keeps the
answer as its ``jobs.result``; the route reads the newest finished one (one row of
``ix_jobs_project_recent``) and never scans the library. A missing or old result
(:data:`~src.config.retention.METADATA_REPORT_MAX_AGE`) starts the job, once, and the route answers
what it has with ``refreshing`` set. The full camera serial is never stored: only its last four
characters.

The report counts only the photos and videos the exclusion rules leave in view. The stored result
keeps the digest of the enabled hide rules it applied (each rule's id and revision, and the count and
largest key of the photos they hide); a result whose digest is not the current one is not served, so
a new or changed rule, or a photo that comes under an unchanged one, never leaves a count of photos
it hides on screen.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.retention import METADATA_REPORT_MAX_AGE
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_report as repo
from src.db.session import async_session_factory, project_tx
from src.domain.capture_metadata import (
    OFFSET_SOURCE_LABELS,
    PARSER_VERSION,
    TIME_SOURCE_LABELS,
    serial_suffix,
)
from src.schemas.curation.library_metadata import CameraRow, MetadataReport
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library.exclusion_filters import NO_VIEW, view_digest, view_filter


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

JOB_KIND = 'library_metadata_report'
NO_OFFSET = 'none'
VIEW_DIGEST = 'view_digest'
"""The key of the stored result beside the report: the digest of the hide rules it applied."""


def offset_key(minutes: int | None) -> str:
    """``+01:00`` for an offset in minutes, ``none`` when the photo has none."""
    if minutes is None:
        return NO_OFFSET
    sign = '-' if minutes < 0 else '+'
    hours, rest = divmod(abs(minutes), 60)
    return f'{sign}{hours:02d}:{rest:02d}'


@dataclass
class _Camera:
    make: str | None
    model: str | None
    suffix: str | None
    photos: int = 0
    videos: int = 0
    time_sources: dict[str, int] = field(default_factory=dict)
    offsets: dict[str, int] = field(default_factory=dict)
    first: dt.datetime | None = None
    last: dt.datetime | None = None


def _iso(value: dt.datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def fold(
    photos: list[repo.PhotoGroup], videos: list[repo.VideoGroup]
) -> tuple[list[CameraRow], int, int]:
    """The camera rows (most photos first) of the groups, with the undated and unreadable totals."""
    cameras: dict[tuple[str | None, str | None, str | None], _Camera] = {}

    def camera(make: str | None, model: str | None, serial: str | None) -> _Camera:
        key = (make, model, serial_suffix(serial))
        return cameras.setdefault(key, _Camera(*key))

    undated = unreadable = 0
    for g in photos:
        c = camera(g.make, g.model, g.serial)
        c.photos += g.photos
        source, offset = g.time_source or 'none', offset_key(g.offset_minutes)
        c.time_sources[source] = c.time_sources.get(source, 0) + g.photos
        c.offsets[offset] = c.offsets.get(offset, 0) + g.photos
        if g.first_taken is not None:
            c.first = g.first_taken if c.first is None else min(c.first, g.first_taken)
        if g.last_taken is not None:
            c.last = g.last_taken if c.last is None else max(c.last, g.last_taken)
        undated += g.undated
        unreadable += g.unreadable
    for v in videos:
        camera(v.make, v.model, v.serial).videos += v.videos
    rows = [
        CameraRow(
            make=c.make,
            model=c.model,
            serial_suffix=c.suffix,
            photos=c.photos,
            videos=c.videos,
            time_sources=c.time_sources,
            offsets=c.offsets,
            first_taken=_iso(c.first),
            last_taken=_iso(c.last),
        )
        for c in cameras.values()
    ]
    rows.sort(
        key=lambda r: (-r.photos, -r.videos, r.make or '', r.model or '', r.serial_suffix or '')
    )
    return rows, undated, unreadable


def labels_of(rows: list[CameraRow]) -> tuple[dict[str, str], dict[str, str]]:
    """The words for each time source and the offset marker that occur in ``rows``."""
    sources = {k for r in rows for k in r.time_sources}
    offsets = {k for r in rows for k in r.offsets}
    return (
        {k: TIME_SOURCE_LABELS[k] for k in sorted(sources) if k in TIME_SOURCE_LABELS},
        {NO_OFFSET: OFFSET_SOURCE_LABELS[NO_OFFSET]} if NO_OFFSET in offsets else {},
    )


async def _compute(session: AsyncSession, project: uuid.UUID) -> MetadataReport:
    """The report of the photos and videos the exclusion rules leave in view (all of them while no
    hide-level rule is enabled), inside the caller's transaction."""
    await repo.set_report_timeout(session)
    view = await view_filter(session, project)
    photos = await repo.photo_groups(session, project, view.where, view.params)
    videos = await repo.video_groups(session, project, view.on('v.photo_key'), view.params)
    tracks = await repo.track_count(session, project)
    rows, undated, unreadable = fold(photos, videos)
    time_labels, offset_labels = labels_of(rows)
    return MetadataReport(
        cameras=rows,
        undated=undated,
        unreadable=unreadable,
        with_location=sum(g.located for g in photos),
        tracks=tracks,
        parser=PARSER_VERSION,
        time_source_labels=time_labels,
        offset_labels=offset_labels,
        computed_at=dt.datetime.now(dt.UTC).isoformat(timespec='seconds'),
        refreshing=False,
    )


async def compute(project: uuid.UUID) -> MetadataReport:
    """The report of the project, from one transaction under the report's statement timeout."""
    async with async_session_factory()() as session, project_tx(session, project):
        return await _compute(session, project)


async def stored_result(project: uuid.UUID) -> dict[str, Any]:
    """The report as the job stores it, beside the digest of the hide rules it applied, both read
    in one transaction."""
    async with async_session_factory()() as session, project_tx(session, project):
        found = await _compute(session, project)
        applied = await view_digest(session, project)
    return {**found.model_dump(mode='json'), VIEW_DIGEST: applied}


async def run_report_job(ctx: JobContext) -> dict[str, Any]:
    """``library_metadata_report``: the stored result is the report and its rules' digest."""
    async with bound_job_project(ctx) as project:
        return await stored_result(project)


def _empty() -> MetadataReport:
    return MetadataReport(
        cameras=[],
        undated=0,
        unreadable=0,
        with_location=0,
        tracks=0,
        parser=PARSER_VERSION,
        time_source_labels={},
        offset_labels={},
        computed_at=None,
        refreshing=True,
    )


def _stale(stored: dict[str, Any], now: dt.datetime) -> bool:
    return now - dt.datetime.fromisoformat(stored['computed_at']) > METADATA_REPORT_MAX_AGE


async def read_report(session: AsyncSession, project: uuid.UUID) -> MetadataReport:
    """The stored report with ``refreshing`` set when it is missing or old and the job was started
    (or is already running). One indexed row read, and the enabled hide rules' revisions (at most 200
    rows); the job never runs inside the request. A report made under other hide rules than the
    enabled ones is not served (it may count photos a rule now hides): the answer is the empty
    report, refreshing."""
    async with project_tx(session, project):
        stored = await repo.newest_result(session, project, JOB_KIND)
        current = await view_digest(session, project)
    report = None if stored is None else dict(stored)
    applied = NO_VIEW if report is None else report.pop(VIEW_DIGEST, NO_VIEW)
    usable = report is not None and applied == current
    now = dt.datetime.now(dt.UTC)
    if report is not None and usable and not _stale(report, now):
        return MetadataReport.model_validate({**report, 'refreshing': False})
    try:
        await start_job(session, JOB_KIND, project)
    except RequestRejectedError as exc:
        if not (isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'):
            raise
    if report is None or not usable:
        return _empty()
    return MetadataReport.model_validate({**report, 'refreshing': True})
