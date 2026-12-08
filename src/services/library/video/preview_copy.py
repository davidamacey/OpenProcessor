"""The hover preview: a short, silent, small H.264 clip of a video, made by the transcode worker (kind
``library_video_transcode``, mode ``preview``) for the grid tile that plays it on hover.

It is :data:`~src.domain.video_codec.PREVIEW_SECONDS` seconds from the start of the video's highlight, or one third
into the video when it has none, at most :data:`~src.domain.video_codec.PREVIEW_LONG_SIDE_PX` on the long side. It
is stored beside the video's other versions (``video_keys.STORED_MODES``), counts in the cache bound like any
version, and is served by its own route; the playback decision never chooses it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.db.repos import video_highlight_reads
from src.domain import video_keys
from src.domain.video_codec import PREVIEW_SECONDS, VideoFacts
from src.services.library.video import ffmpeg, gpu_media, job_common, mp4_copy, transcode


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.db.repos import video_playables as repo
    from src.tasks.runtime.context import JobContext

MODE: Final = 'preview'
#: A preview is seconds long: a run that takes longer than this is stuck.
TIMEOUT_S: Final = 300.0
#: With no highlight the preview starts this share of the way into the video.
FALLBACK_SHARE: Final = 1 / 3


def preview_start(facts: VideoFacts, highlight_start_s: float | None) -> float:
    """Where the preview starts: the highlight's start, else one third into the video; never so late that
    the preview would be cut short of its length, unless the video itself is shorter."""
    duration = facts.duration_s or 0.0
    start = duration * FALLBACK_SHARE if highlight_start_s is None else highlight_start_s
    return max(0.0, min(start, duration - PREVIEW_SECONDS))


async def _convert(
    ctx: JobContext,
    playable: repo.JobPlayable,
    folder: str,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> dict[str, Any]:
    async with ctx.session() as session:
        highlight = await video_highlight_reads.start_of(
            session, job_common.project_of(ctx), playable.photo_key
        )
    start = preview_start(playable.facts, highlight)
    nvdec = await transcode.nvdec_proven(ctx)
    size = await mp4_copy.write_mp4(
        ctx,
        playable,
        store,
        run_ffmpeg,
        final_key=video_keys.preview_file(folder),
        argv_of=lambda src, part: transcode.preview_argv(
            playable.facts, src, part, nvdec=nvdec, start_s=start
        ),
        timeout_s=TIMEOUT_S,
        label='preview',
    )
    return {
        'bytes': size,
        'ready_s': min(playable.facts.duration_s or 0.0, PREVIEW_SECONDS),
        **gpu_media.record(
            MODE,
            encoder=gpu_media.NVENC_ONLY,
            decode=gpu_media.plan_decode(playable.facts, nvdec),
        ),
    }


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_transcode`` for mode ``preview``."""
    return await job_common.run_bound(
        ctx,
        mode=MODE,
        convert=lambda ctx, playable, folder, store: _convert(
            ctx, playable, folder, store, ffmpeg.run
        ),
    )
