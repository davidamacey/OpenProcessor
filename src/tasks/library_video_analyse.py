"""The video analysis job: a thin registration over ``services.library.video.analyse_run``."""

from __future__ import annotations

from typing import Any, Final

from src.clients.video_engine import VideoEngineClient
from src.config.video_engine import VideoEngineSettings
from src.services.library.video import analyse_run
from src.services.models.job_pool import TRITON_CLIENT, open_triton_pool
from src.tasks.runtime.register import register_job


async def _video_engine() -> Any:
    """The engine channels of this delivery (closed by the task wrapper with the other clients)."""
    return VideoEngineClient(VideoEngineSettings.from_env().urls)


async def _photo_engine() -> Any:
    """The photo engine's pool for this delivery's event loop (a gRPC channel belongs to the loop that opened
    it); the runtime closes it with the job. The video's stills and poster go through it."""
    from src.clients.frame_engine import open_pool

    return await open_pool(pool_size=2, max_concurrent=4)


CLIENT_FACTORIES: Final = {
    analyse_run.ENGINE_CLIENT: _video_engine,
    analyse_run.PHOTO_ENGINE_CLIENT: _photo_engine,
    TRITON_CLIENT: open_triton_pool,
}

register_job('library_video_analyse', analyse_run.run_job, client_factories=CLIENT_FACTORIES)
