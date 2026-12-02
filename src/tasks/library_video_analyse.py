"""The video analysis job: a thin registration over ``services.library.video.analyse_run``."""

from __future__ import annotations

from typing import Any

from src.clients.video_engine import VideoEngineClient
from src.config.video_engine import VideoEngineSettings
from src.services.library.video import analyse_run
from src.tasks.runtime.register import register_job


async def _video_engine() -> Any:
    """The engine channels of this delivery (closed by the task wrapper with the other clients)."""
    return VideoEngineClient(VideoEngineSettings.from_env().urls)


register_job(
    'library_video_analyse',
    analyse_run.run_job,
    client_factories={analyse_run.ENGINE_CLIENT: _video_engine},
)
