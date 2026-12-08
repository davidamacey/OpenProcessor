"""``op.periodic.video_cache``: start the job that keeps prepared videos within ``OP_MEDIA_CACHE_MAX_GB``.

The job itself (``services/library/video/cache_job.py``) runs on the ``media_remux`` queue: removing a
version's files needs the store read-write, which only the media workers (and the API) mount. One
job at a time (its exclusive group); the key names the 10-minute slot, so a message delivered twice
starts one job. The bound travels in the job's parameters: the media workers get no ``.env``, the
periodic worker does.
"""

from __future__ import annotations

import time
from typing import Final

from src.services.library.video import lifecycle
from src.services.periodic.runner import start_job_or_busy


SLOT_S: Final = 600


async def tick(now: float | None = None) -> bool:
    """Start the cache job of this slot; ``False`` when the previous one is still running."""
    slot = int((time.time() if now is None else now) // SLOT_S)
    return await start_job_or_busy(
        None,
        'library_video_cache',
        f'video_cache:{slot}',
        params={'cap_bytes': str(lifecycle.cache_cap_bytes())},
    )
