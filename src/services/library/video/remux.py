"""The remux job (Jellyfin's "direct stream"): copy the video stream into an MP4 a browser opens.

A clip the browser refuses only because of its wrapper or its sound (an iPhone clip tagged ``hev1``,
a QuickTime ``mov``, uncompressed PCM audio) is rewritten without touching the picture: the video
stream is copied (``-c:v copy``, ``hev1`` retagged ``hvc1``), the audio is copied when a browser
decodes it and encoded to AAC when it does not, and ``+faststart`` moves the index to the front so
playback starts at once (ffmpeg-formats, "mov, mp4, ismv": ``movflags``). The output is written
to ``remux.mp4.part`` in the attempt's own folder and renamed when complete, so the file route never
serves half a file, and a failure removes the folder. The job is written against the row's
``job_id``: a row that was replaced while the job waited matches nothing and the job ends quietly.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import RootNotConfiguredError
from src.domain import video_keys
from src.domain.video_codec import BROWSER_AUDIO, HEVC_FOURCCS, VideoFacts
from src.services.library.video import ffmpeg, job_common


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from src.db.repos import video_playables as repo
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

SOFT_LIMIT_S: Final = 1800
BASE_TIMEOUT_S: Final = 60
TIMEOUT_PER_GB_S: Final = 60
#: What is left of the kind's soft limit for the job's own writes after the child ends.
LIMIT_MARGIN_S: Final = 120
_GB: Final = 1024**3
MODE: Final = 'remux'
AUDIO_BITRATE: Final = '192k'


def remux_argv(facts: VideoFacts, src: Path, dst: Path) -> list[str]:
    """The ffmpeg argv that copies the first video and audio stream of ``src`` into MP4 ``dst``.

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    audio = (
        ['-c:a', 'copy']
        if facts.audio_codec is None or facts.audio_codec in BROWSER_AUDIO
        else ['-c:a', 'aac', '-b:a', AUDIO_BITRATE]
    )
    tag = ['-tag:v', 'hvc1'] if facts.codec in HEVC_FOURCCS else []
    return [
        '-y',
        *ffmpeg.input_args(facts.container, src),
        '-map',
        '0:v:0',
        '-map',
        '0:a:0?',
        '-c:v',
        'copy',
        *tag,
        *audio,
        '-movflags',
        '+faststart',
        '-f',
        'mp4',
        str(dst),
    ]


def remux_timeout_s(size_bytes: int | None) -> float:
    """``60 s + 60 s per GB`` of the original, never past the kind's soft limit."""
    gigabytes = (size_bytes or 0) / _GB
    return min(BASE_TIMEOUT_S + TIMEOUT_PER_GB_S * gigabytes, SOFT_LIMIT_S - LIMIT_MARGIN_S)


async def _convert(
    ctx: JobContext,
    playable: repo.JobPlayable,
    folder: str,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> dict[str, Any]:
    try:
        src = store.local_path_for(playable.path)
    except (RootNotConfiguredError, ValueError, OSError):
        raise job_common.failure('source_unreadable') from None
    if playable.source_state != 'present' or not src.is_file():
        raise job_common.failure('source_unreadable')
    final_key = video_keys.remux_file(folder)
    part = store.reserve_path(video_keys.remux_part_file(folder))
    argv = remux_argv(playable.facts, src, part)
    progress = job_common.Progress(
        ctx, playable.playable_key, lambda seconds: (seconds, job_common.path_bytes(part))
    )
    result = await asyncio.to_thread(
        lambda: run_ffmpeg(
            argv,
            timeout_s=remux_timeout_s(playable.facts.size_bytes),
            on_progress=progress,
            cancelled=progress.stop_requested,
        )
    )
    if not result.ok:
        logger.warning(
            'remux_failed job_id=%s returncode=%s stderr=%s',
            ctx.job_id,
            result.returncode,
            result.stderr_tail[-500:],
        )
        raise job_common.failure(
            ffmpeg.classify(
                result.returncode, result.stderr_tail, result.timed_out, result.cancelled
            )
        )
    store.commit(video_keys.remux_part_file(folder), final_key)
    return {
        'bytes': job_common.path_bytes(store.local_path_for(final_key)),
        'ready_s': playable.facts.duration_s or 0.0,
    }


async def execute(
    ctx: JobContext,
    *,
    project_key: int,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run,
) -> dict[str, Any]:
    """Prepare the remux the job was started for and store the row's outcome (the shared shell is
    :func:`job_common.execute`)."""
    return await job_common.execute(
        ctx,
        mode=MODE,
        project_key=project_key,
        store=store,
        convert=lambda ctx, playable, folder, store: _convert(
            ctx, playable, folder, store, run_ffmpeg
        ),
    )


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_remux``."""
    return await job_common.run_bound(
        ctx,
        mode=MODE,
        convert=lambda ctx, playable, folder, store: _convert(
            ctx, playable, folder, store, ffmpeg.run
        ),
    )
