"""``op.periodic.video_prepare``: start the job that makes, ahead of any request, the video versions the app is about
to show (``services/library/video/prepare_ahead.py``), every 10 minutes.

The tick takes the deployment-wide advisory lock for the start and hands the job the cache bound and whether the
server has an encoder (the server setting ``videos.transcode``), because the media workers have no ``.env``. One job at a time (its exclusive group); the key
names the 10-minute slot, so a message delivered twice starts one job.
"""

from __future__ import annotations

import time
from typing import Final

from src.config.advisory_locks import LIBRARY_VIDEO_PREPARE
from src.services.library.video import lifecycle, prepare_ahead
from src.services.periodic.runner import start_job_or_busy, tick_lock
from src.services.server_settings import store


SLOT_S: Final = 600


async def tick(now: float | None = None) -> bool:
    """Start the prepare-ahead job of this slot; ``False`` when another tick holds the lock or the previous job is
    still running."""
    slot = int((time.time() if now is None else now) // SLOT_S)
    async with tick_lock(LIBRARY_VIDEO_PREPARE) as held:
        if not held:
            return False
        return await start_job_or_busy(
            None,
            prepare_ahead.KIND,
            f'video_prepare:{slot}',
            params={
                'cap_bytes': str(lifecycle.cache_cap_bytes()),
                'transcode': (await store.current()).videos.transcode,
            },
        )
