"""The analysis copy: a progressive H.264 MP4 of a video the video engine's decoder cannot read (ProRes, a
codec or profile NVDEC lacks), made by the transcode worker (kind ``library_video_transcode``, mode ``analysis``).

The copy is stored beside a video's prepared versions (``video_keys.STORED_MODES``) and never served: the engine
reads it by path (route ``video_prepared``). It is made like the HLS version, without the audio and in one file,
with the rotation and the tone mapping applied to the pixels (so the analysis asks the engine for rotation 0).
When it is ready the analysis of the video starts; when it cannot be made (the job fails or crashes) the analysis
starts too, marked ``analysis_copy: failed``: it asks the engine about the original again and refuses the video
by the engine's own word, ``video_unreadable`` for a damaged file and ``video_codec`` for a codec nothing reads,
which this job cannot tell apart from ffmpeg's text alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.domain import video_keys
from src.domain.video_analysis import COPY_FAILED, COPY_FAILED_PARAM
from src.domain.video_codec import TRANSCODE_BITRATE, VideoFacts
from src.services.library.video import ffmpeg, gpu_media, job_common, mp4_copy, transcode
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from src.db.repos import video_playables as repo
    from src.tasks.runtime.context import JobContext

MODE: Final = 'analysis'
#: The copy is for the machine: a lower quality than the one a person watches, with a key frame every two seconds
#: of a 30 frame video so the engine's seek lands near any resume point.
CQ: Final = 30
GOP: Final = '60'


def analysis_argv(facts: VideoFacts, src: Path, dst: Path, *, nvdec: bool) -> list[str]:
    """The ffmpeg argv that writes the first video stream of ``src`` to MP4 ``dst`` as H.264 on the card.

    The source's chapters are left out (``-map_chapters -1``): the mp4 muxer would write them as a text track as long
    as the whole film, and qtdemux, which the engine reads the file with, drops a video track shorter than a fifth
    of the movie as a "preview" and finds no stream.

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    decode, source = transcode.source_options(facts, nvdec)
    hardware = decode.hardware
    return [
        '-y',
        *source,
        *ffmpeg.input_args(facts.container, src),
        '-map', '0:v:0', '-map_chapters', '-1', '-an', '-sn', '-dn',
        *(['-noautoscale'] if hardware else []),
        '-vf', transcode.video_filter(facts, hardware_decode=hardware),
        *gpu_media.nvenc_args(cq=CQ, maxrate=TRANSCODE_BITRATE, bufsize=2 * TRANSCODE_BITRATE),
        '-g', GOP, '-movflags', '+faststart', '-f', 'mp4', str(dst),
    ]  # fmt: skip


async def _convert(
    ctx: JobContext,
    playable: repo.JobPlayable,
    folder: str,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> dict[str, Any]:
    nvdec = await transcode.nvdec_proven(ctx)
    size = await mp4_copy.write_mp4(
        ctx,
        playable,
        store,
        run_ffmpeg,
        final_key=video_keys.analysis_file(folder),
        argv_of=lambda src, part: analysis_argv(playable.facts, src, part, nvdec=nvdec),
        timeout_s=transcode.SOFT_LIMIT_S - transcode.LIMIT_MARGIN_S,
        label='analysis_copy',
    )
    return {
        'bytes': size,
        'ready_s': playable.facts.duration_s or 0.0,
        **gpu_media.record(
            MODE,
            encoder=gpu_media.NVENC_ONLY,
            decode=gpu_media.plan_decode(playable.facts, nvdec),
        ),
    }


async def _analyse_again(ctx: JobContext, *, copy_failed: bool) -> None:
    """Start the analysis of the video once more (the copy job is its follow-up either way)."""
    if ctx.project_id is None:
        return
    params = {'image_id': str(ctx.params['image_id']), 'priority': 'fresh'}
    if copy_failed:
        params[COPY_FAILED_PARAM] = COPY_FAILED
    await start_job_or_busy(
        ctx.project_id,
        'library_video_analyse',
        f'video-analyse-copy{"-failed" if copy_failed else ""}:{ctx.params["image_id"]}:{ctx.job_id}',
        params=params,
        requested_by='analysis_copy',
        parent_job_id=ctx.job_id,
    )


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_transcode`` for mode ``analysis``: make the copy, then start the
    analysis of the video; a copy that cannot be made starts it marked failed, so the video is refused."""
    try:
        outcome = await job_common.run_bound(
            ctx,
            mode=MODE,
            convert=lambda ctx, playable, folder, store: _convert(
                ctx, playable, folder, store, ffmpeg.run
            ),
        )
    except Exception:
        # any end but a copy (a failed conversion, a crash) must reach the video's ledger row, which waits for this job
        await _analyse_again(ctx, copy_failed=True)
        raise
    if outcome.get('bytes'):
        await _analyse_again(ctx, copy_failed=False)
    return outcome
