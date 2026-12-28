"""``op.periodic.video_dispatch``: queue the video analysis jobs the engines have room for, every minute.

The tick reads each engine's ``Status`` (``src/clients/video_engine.py``), the library projects and the work
lists (``services/library/video/dispatch.py``), and starts at most as many jobs as the engines can hold. It
holds the deployment-wide advisory lock for the pass, so two ticks never queue the same videos. With
``OP_VIDEO_ANALYSE=off``, or no engine ready, it queues nothing.
"""

from __future__ import annotations

import asyncio

from src.clients.video_engine import VideoEngineClient
from src.config.advisory_locks import LIBRARY_VIDEO_DISPATCH
from src.config.engine_client import REFUSED_CODE
from src.config.video_engine import VideoEngineSettings
from src.core.logging import get_logger
from src.services.library.video import dispatch
from src.services.library.video.engine_state import publish_engines_ready
from src.services.periodic.runner import read_tick_projects, tick_lock


logger = get_logger(__name__)


async def tick() -> dict[str, int]:
    """One pass; ``{project slug: jobs queued}`` (empty when analysis is off, the engines are not ready or
    another tick holds the lock)."""
    settings = VideoEngineSettings.from_env()
    if settings.analyse == 'off':
        return {}
    async with tick_lock(LIBRARY_VIDEO_DISPATCH) as held:
        if not held:
            return {}
        engines = VideoEngineClient(settings.urls)
        try:
            statuses = await engines.statuses()
        finally:
            await engines.close()
        ready = dispatch.capacity(statuses) > 0
        await publish_engines_ready(ready=ready)
        if not ready:
            refused = any(s.refused for s in statuses)
            logger.info(
                'video_dispatch_idle',
                reason=REFUSED_CODE if refused else 'no video engine is ready',
            )
            return {}
        projects = [
            p for p in await asyncio.to_thread(read_tick_projects) if p.record.kind == 'library'
        ]
        return await dispatch.dispatch(statuses, projects)
