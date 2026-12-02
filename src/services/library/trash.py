"""The trash: moving photos in and out, and the list of what is in it.

Moving is a photo act (:mod:`src.services.library.annotations`): a ``trashed`` or ``untrashed``
claim per photo, and the visibility follows from the fold. The list is :func:`query.build` over the
order ``trashed`` (``ix_photo_state_trashed``), with the days each photo has left.

Emptying the trash is the erasure runner's (``services.erasure.runner``, subject ``trash``): the
request fixes a watermark on the database's clock, counts what the runner would erase up to it, and
starts job ``library_trash_empty`` with that watermark, so a photo trashed after the person looked is
not erased. The expiry (``services.periodic.library_trash``) starts ``library_trash_expire`` the same way.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from src.config.retention import TRASH_RETENTION_DAYS
from src.db.repos.library_media_trash import media_counts
from src.db.repos.library_trash import database_now, trash_counts, trashed_at_of
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_trash import TrashEmptyResponse, TrashPage, TrashTile
from src.services.erasure.kept import kept_preview
from src.services.erasure.runner import TRASH, TrashedBefore
from src.services.jobs.service import start_job
from src.services.library import quarantine, query
from src.services.library.tiles import tiles_for


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


def days_left(trashed_at: dt.datetime, now: dt.datetime) -> int:
    """Whole days the photo stays: the retention less the whole days since it was trashed."""
    return max(0, TRASH_RETENTION_DAYS - (now - trashed_at).days)


async def list_trash(
    session: AsyncSession, project: uuid.UUID, *, cursor: str | None, limit: int
) -> TrashPage:
    """One page of the trash, newest trashed first.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    async with project_tx(session, project):
        scope = await query.library_scope(session, project)
        spec = query.ListSpec(LibraryFilterSpec(visibility='trash'), order='trashed')
        page = await query.page_keys(session, scope, spec, cursor=cursor, limit=limit)
        total = await query.count(session, scope, spec)
        when = await trashed_at_of(session, project, page.photo_keys)
        keys = [k for k in page.photo_keys if k in when]
        tiles = await tiles_for(session, scope, keys)
    now = dt.datetime.now(dt.UTC)
    return TrashPage(
        photos=[
            TrashTile(
                **tile.model_dump(),
                trashed_at=when[k].isoformat(),
                days_left=days_left(when[k], now),
            )
            for k, tile in zip(keys, tiles, strict=True)
        ],
        retention_days=TRASH_RETENTION_DAYS,
        next_cursor=page.next_cursor,
        **total.as_wire(),
    )


EMPTY_JOB_KIND = 'library_trash_empty'


def _items(n_photos: int, n_videos: int, n_tracks: int) -> str:
    parts = [f'{n_photos} photos']
    if n_videos:
        parts.append(f'{n_videos} {"video" if n_videos == 1 else "videos"}')
    if n_tracks:
        parts.append(f'{n_tracks} GPS {"track" if n_tracks == 1 else "tracks"}')
    return ' and '.join([', '.join(parts[:-1]), parts[-1]]) if len(parts) > 1 else parts[0]


class TrashChangedError(Exception):
    """The trash holds another number of items than the person confirmed (409)."""

    def __init__(self, n_photos: int, n_videos: int = 0, n_tracks: int = 0) -> None:
        super().__init__(
            f'The trash changed: {_items(n_photos, n_videos, n_tracks)} are in it now.'
        )


def erasure_params(watermark: dt.datetime) -> dict[str, str]:
    """The job parameters the erasure runner reads for the trash of a library up to ``watermark``."""
    return {'subject': TRASH, 'watermark': watermark.isoformat()}


async def empty_trash(
    project: uuid.UUID, *, dry_run: bool, confirm_count: int | None
) -> TrashEmptyResponse:
    """The counts of emptying the trash, and with a confirmed count the job that does it. A video is a
    trashed photo; the answer counts it apart from the photos, and the confirmed count is their sum plus
    the GPS tracks.

    Raises:
        TrashChangedError: ``confirm_count`` is not the number of photos in the trash (409).
    """
    async with async_session_factory()() as session, project_tx(session, project):
        watermark = await database_now(session)
        counts = await trash_counts(session, project, watermark)
        media = await media_counts(session, project, watermark)
        n_quarantine = await quarantine.to_move(session, project, watermark)
    n_photos = counts.n_photos - media.n_videos
    total = counts.n_photos + media.n_tracks
    if not dry_run and confirm_count != total:
        raise TrashChangedError(n_photos, media.n_videos, media.n_tracks)
    kept = await kept_preview(project, TrashedBefore(watermark))
    job_id = None
    if not dry_run:
        async with async_session_factory()() as session:
            started = await start_job(
                session,
                EMPTY_JOB_KIND,
                project,
                params=erasure_params(watermark),
                requested_by='api',
            )
        job_id = str(started.job.id)
    return TrashEmptyResponse(
        dry_run=dry_run,
        n_photos=n_photos,
        n_items=counts.n_items,
        n_faces=counts.n_faces,
        n_videos=media.n_videos,
        n_tracks=media.n_tracks,
        n_track_points=media.n_track_points,
        n_quarantine=n_quarantine,
        kept_for_models=kept,
        job_id=job_id,
    )
