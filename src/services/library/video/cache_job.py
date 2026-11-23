"""The body of job kind ``library_video_cache``: fail dead preparations, clear the folders of videos
that are gone, then keep the cache bound.

A job rather than a periodic body because it removes files: it runs in a media worker, which mounts
the store read-write. The 10-minute tick (``services/periodic/video_cache.py``) only starts it and passes the bound
(``cap_bytes``) from its own settings, because the media workers have no ``.env``.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import TYPE_CHECKING, Any

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.session import async_session_factory
from src.services.library.video import cache, lifecycle


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)


async def run(ctx: JobContext) -> dict[str, Any]:
    """Reap dead preparations and orphaned folders, then evict down to 90 percent when over the bound."""
    store = build_rooted_store(storage_root_paths())
    factory = async_session_factory()
    reaped = await cache.reap_dead(factory, lifecycle.PLAYABLE_START_GRACE_S, store=store)
    orphaned = await cache.reap_orphans(factory, store=store)
    report = await cache.evict_over_bound(
        factory, int(ctx.params['cap_bytes']), dt.datetime.now(dt.UTC), store=store
    )
    if reaped or orphaned or report.evicted:
        logger.info(
            'video_cache reaped=%s orphaned=%s evicted=%s bytes_before=%s bytes_after=%s',
            reaped,
            orphaned,
            report.evicted,
            report.bytes_before,
            report.bytes_after,
        )
    return {
        'reaped': reaped,
        'orphaned': orphaned,
        'evicted': report.evicted,
        'kept_after_error': report.kept_after_error,
        'bytes_before': report.bytes_before,
        'bytes_after': report.bytes_after,
    }
