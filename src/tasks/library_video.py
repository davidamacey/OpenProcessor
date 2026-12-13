"""Tasks of the library video preparations: thin registrations over ``services.library.video``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.services.curation.region_text_reread import ENGINE_CLIENT
from src.services.library import region_chain
from src.services.library.video import (
    analysis_copy,
    cache_job,
    objects_job,
    prepare_ahead,
    preview_copy,
    remux,
    storyboard_job,
    transcode,
)
from src.services.models.job_pool import TRITON_CLIENT, open_triton_pool
from src.tasks.region_text import frame_engine_client
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext


async def _transcode(ctx: JobContext) -> dict[str, Any]:
    """The transcode kind makes the HLS version a person plays, or, for ``mode: analysis``, the progressive copy
    the video engine reads, or, for ``mode: preview``, the silent hover clip."""
    mode = ctx.params.get('mode')
    if mode == analysis_copy.MODE:
        return await analysis_copy.run(ctx)
    if mode == preview_copy.MODE:
        return await preview_copy.run(ctx)
    return await transcode.run(ctx)


register_job(
    objects_job.JOB_KIND,
    objects_job.run_job,
    client_factories={ENGINE_CLIENT: frame_engine_client, TRITON_CLIENT: open_triton_pool},
    after_end=region_chain.after_pass,
)
register_job('library_video_remux', remux.run)
register_job('library_video_cache', cache_job.run)
register_job('library_video_transcode', _transcode)
register_job('library_video_storyboard', storyboard_job.run)
register_job('library_video_prepare_ahead', prepare_ahead.run)
