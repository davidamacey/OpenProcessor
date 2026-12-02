"""The analysis copy: a progressive H.264 MP4 of a video the video engine's decoder cannot read (ProRes, a
codec or profile NVDEC lacks), made by the transcode worker (kind ``library_video_transcode``, mode ``analysis``).

The copy is stored beside a video's prepared versions (``video_keys.STORED_MODES``) and never served: the engine
reads it by path (route ``video_prepared``). It is made like the HLS version, without the audio and in one file,
with the rotation and the tone mapping applied to the pixels (so the analysis asks the engine for rotation 0).
When it is ready the analysis of the video starts; when it cannot be made the video is refused ``video_codec``,
for good (the ledger row is ``failed``).
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Final

from src.db.repos.analysers import LedgerEntry, record_ledger
from src.db.repos.photos import photo_keys_by_image_id
from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.domain.video_codec import TRANSCODE_BITRATE, VideoFacts
from src.services.jobs.bound import bound_job_project
from src.services.library.video import ffmpeg, job_common, transcode
from src.services.library.video.register import ANALYSER_KIND, video_analyser
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from src.db.repos import video_playables as repo
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

MODE: Final = 'analysis'
REFUSAL: Final = 'video_codec'
#: The copy is for the machine: a lower quality than the one a person watches, with a key frame every two seconds
#: of a 30 frame video so the engine's seek lands near any resume point.
CQ: Final = '30'
GOP: Final = '60'


def analysis_argv(facts: VideoFacts, src: Path, dst: Path, *, nvdec: bool) -> list[str]:
    """The ffmpeg argv that writes the first video stream of ``src`` to MP4 ``dst`` as H.264 on the card.

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    hardware = nvdec and transcode.hardware_decodable(facts)
    decode = ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda'] if hardware else []
    rotated = (facts.rotation_deg or 0) in (90, 180, 270)
    orient = ['-noautorotate', *(['-display_rotation', '0'] if rotated else [])]
    return [
        '-y',
        *decode,
        *orient,
        *ffmpeg.input_args(facts.container, src),
        '-map', '0:v:0', '-an', '-sn', '-dn',
        *(['-noautoscale'] if hardware else []),
        '-vf', transcode.video_filter(facts, hardware_decode=hardware),
        '-c:v', 'h264_nvenc', '-preset', 'p5', '-profile:v', 'high',
        '-rc', 'vbr', '-cq', CQ, '-maxrate', str(TRANSCODE_BITRATE), '-bufsize', str(2 * TRANSCODE_BITRATE),
        '-g', GOP, '-movflags', '+faststart', '-f', 'mp4', str(dst),
    ]  # fmt: skip


async def _convert(
    ctx: JobContext,
    playable: repo.JobPlayable,
    folder: str,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> dict[str, Any]:
    final_key = video_keys.analysis_file(folder)
    part_key = final_key + '.part'
    nvdec = await transcode.nvdec_proven(ctx)
    async with job_common.source_file(store, playable.path, playable.source_state) as src:
        part = store.reserve_path(part_key)
        try:
            progress = job_common.Progress(
                ctx, playable.playable_key, lambda seconds: (seconds, job_common.path_bytes(part))
            )
            result = await asyncio.to_thread(
                lambda: run_ffmpeg(
                    analysis_argv(playable.facts, src, part, nvdec=nvdec),
                    timeout_s=transcode.SOFT_LIMIT_S - transcode.LIMIT_MARGIN_S,
                    on_progress=progress,
                    cancelled=progress.stop_requested,
                )
            )
            if not result.ok:
                logger.warning(
                    'analysis_copy_failed job_id=%s returncode=%s stderr=%s',
                    ctx.job_id,
                    result.returncode,
                    result.stderr_tail[-500:],
                )
                raise job_common.failure(
                    ffmpeg.classify(
                        result.returncode, result.stderr_tail, result.timed_out, result.cancelled
                    )
                )
            size = part.stat().st_size
            await asyncio.to_thread(store.commit, part_key, final_key)
        finally:
            await asyncio.to_thread(job_common.drop_scratch_file, store, part)
    return {'bytes': size, 'ready_s': playable.facts.duration_s or 0.0}


async def _refuse(ctx: JobContext) -> None:
    """The copy could not be made: the video is refused ``video_codec``, for good."""
    async with bound_job_project(ctx) as project, ctx.session() as session:
        image_id = str(ctx.params['image_id'])
        photo = (await photo_keys_by_image_id(session, project, [image_id])).get(image_id)
        if photo is None:
            return
        analyser = await video_analyser(session)
        await record_ledger(
            session, project, [LedgerEntry(photo, ANALYSER_KIND, analyser, 'failed', REFUSAL)]
        )


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_transcode`` for mode ``analysis``: make the copy, then start the
    analysis of the video; a copy that cannot be made refuses the video."""
    try:
        outcome = await job_common.run_bound(
            ctx,
            mode=MODE,
            convert=lambda ctx, playable, folder, store: _convert(
                ctx, playable, folder, store, ffmpeg.run
            ),
        )
    except JobFailedError:
        await _refuse(ctx)
        raise
    if ctx.project_id is not None and outcome.get('bytes'):
        await start_job_or_busy(
            ctx.project_id,
            'library_video_analyse',
            f'video-analyse-copy:{ctx.params["image_id"]}:{ctx.job_id}',
            params={'image_id': str(ctx.params['image_id']), 'priority': 'fresh'},
            requested_by='analysis_copy',
            parent_job_id=ctx.job_id,
        )
    return outcome
