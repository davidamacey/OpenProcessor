"""The cache bound of prepared video versions (``OP_MEDIA_CACHE_MAX_GB``), kept by a 10-minute tick.

The bound is deployment-wide, so the tick reads every project's rows in a deployment transaction.
Rows that prepare but whose job is gone are first failed (``job_lost``) and their folders removed,
so the bytes of a dead attempt do not count for ever. The folders of videos that no longer have a row
(a clip that became a Live Photo's motion member) are removed too (:func:`reap_orphans`). Then, while ready plus preparing bytes are
above 90 percent of the bound, ``ready`` rows go least recently played first, files before rows. A
row played in the last hour is kept (a browser may still hold one of its segments for an hour), and
a ``preparing`` row is never evicted.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from prometheus_client import Gauge

from src.db.repos import video_playables as repo
from src.db.session import deployment_tx
from src.domain import video_keys


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

logger = logging.getLogger(__name__)

TARGET_FRACTION: Final = 0.9
KEEP_PLAYED_WITHIN: Final = dt.timedelta(minutes=60)
PAGE_SIZE: Final = 100
#: One tick removes at most this many pages and reaps at most this many rows; the next tick goes on.
MAX_PAGES: Final = 50
MAX_REAPED: Final = 500

OP_MEDIA_CACHE_BYTES = Gauge(
    'op_media_cache_bytes',
    'Bytes of prepared video versions (ready and preparing) after the last eviction tick.',
    multiprocess_mode='livemostrecent',
)


class _Store(Protocol):
    def delete_prefix(self, prefix: str) -> int: ...

    def list_prefix(self, prefix: str) -> list[str]: ...


@dataclass(frozen=True)
class CacheReport:
    """What one eviction saw and did: bytes before and after, rows evicted, rows kept after an error."""

    bytes_before: int
    bytes_after: int
    evicted: int
    kept_after_error: int


def _folder(row: repo.FolderRow) -> str:
    return video_keys.playable_folder(row.project_key, row.image_id, row.mode, row.playable_key)


async def _remove_files(store: _Store, row: repo.FolderRow) -> bool:
    """``False`` (and a log line) when the folder could not be removed: the row stays for the next tick."""
    try:
        await asyncio.to_thread(store.delete_prefix, _folder(row))
    except OSError as exc:
        logger.warning('video_cache_remove_failed playable_key=%s error=%s', row.playable_key, exc)
        return False
    return True


async def reap_dead(
    session_factory: async_sessionmaker[AsyncSession], grace_s: float, *, store: _Store
) -> int:
    """Fail the preparing rows whose job cannot finish and remove their folders; the number reaped."""
    reaped = 0
    async with session_factory() as session, deployment_tx(session, 'dead video preparations'):
        for row in await repo.dead_rows(session, grace_s, MAX_REAPED):
            if await _remove_files(store, row) and await repo.set_failed(
                session, row.playable_key, 'job_lost'
            ):
                reaped += 1
    return reaped


async def reap_orphans(session_factory: async_sessionmaker[AsyncSession], *, store: _Store) -> int:
    """Remove the prepared folders of videos that no longer have a row; the number of videos cleared.

    A video row can go while its prepared files stay (a clip that became a Live Photo's motion member
    is deleted, and its playable rows with it, by the library worker, whose store is read-only), so the
    rows cannot name those folders any more: they are found by listing each project's video folder.
    A prepare job writes its folder only after its video row exists, so a folder without a video row
    is never in use. Stops after :data:`MAX_REAPED` videos; the next tick goes on.
    """
    cleared = 0
    async with session_factory() as session, deployment_tx(session, 'orphaned video folders'):
        for project_key in await repo.project_keys(session):
            files = await asyncio.to_thread(store.list_prefix, video_keys.videos_root(project_key))
            ids = {v for k in files if (v := video_keys.image_id_of(k)) is not None}
            for image_id in await repo.videos_without_row(session, project_key, sorted(ids)):
                if cleared >= MAX_REAPED:
                    return cleared
                folder = video_keys.video_folder(project_key, image_id)
                try:
                    await asyncio.to_thread(store.delete_prefix, folder)
                except OSError as exc:
                    logger.warning('video_cache_orphan_failed folder=%s error=%s', folder, exc)
                else:
                    cleared += 1
    return cleared


async def bytes_in_use(session_factory: async_sessionmaker[AsyncSession]) -> int:
    """Bytes of every prepared version of every project, preparing and ready alike."""
    async with session_factory() as session, deployment_tx(session, 'video cache size'):
        return await repo.total_bytes(session)


async def _evict_page(
    session: AsyncSession,
    store: _Store,
    page: list[repo.FolderRow],
    total: int,
    target: int,
) -> tuple[int, int, int]:
    """Remove rows of ``page`` while ``total`` is above ``target``: ``(total, evicted, kept)``."""
    evicted = kept = 0
    for row in page:
        if total <= target:
            break
        if not await _remove_files(store, row):
            kept += 1
            continue
        if await repo.delete(session, row.playable_key):
            total -= row.bytes
            evicted += 1
    return total, evicted, kept


async def evict_over_bound(
    session_factory: async_sessionmaker[AsyncSession],
    cap_bytes: int,
    now: dt.datetime,
    *,
    store: _Store,
) -> CacheReport:
    """Bring ready plus preparing bytes to at most 90 percent of ``cap_bytes`` and set the gauge.

    Does nothing while the total is at most ``cap_bytes``.
    """
    before = total = await bytes_in_use(session_factory)
    evicted = kept = 0
    after: tuple[dt.datetime, int] | None = None
    target = int(cap_bytes * TARGET_FRACTION)
    # eviction starts over the bound and goes down to the target, so it is not run at every tick
    pages = MAX_PAGES if total > cap_bytes else 0
    while total > target and pages > 0:
        pages -= 1
        async with session_factory() as session, deployment_tx(session, 'video cache eviction'):
            page = await repo.lru_page(session, now - KEEP_PLAYED_WITHIN, after, PAGE_SIZE)
            if not page:
                break
            total, done, skipped = await _evict_page(session, store, page, total, target)
        evicted, kept = evicted + done, kept + skipped
        after = (page[-1].last_played_at, page[-1].playable_key)
        if len(page) < PAGE_SIZE:
            break
    OP_MEDIA_CACHE_BYTES.set(total)
    return CacheReport(before, total, evicted, kept)
