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
import concurrent.futures
import errno
import logging
import time
from typing import TYPE_CHECKING, Any, Final, Protocol

from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import video_playables as repo
from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.domain.video_codec import BROWSER_AUDIO, HEVC_FOURCCS, VideoFacts
from src.services.jobs.bound import bound_job_project
from src.services.library.video import ffmpeg


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable
    from pathlib import Path

    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

SOFT_LIMIT_S: Final = 1800
BASE_TIMEOUT_S: Final = 60
TIMEOUT_PER_GB_S: Final = 60
#: What is left of the kind's soft limit for the job's own writes after the child ends.
LIMIT_MARGIN_S: Final = 120
PROGRESS_EVERY_S: Final = 5.0
_PROGRESS_WRITE_WAIT_S: Final = 10.0
_GB: Final = 1024**3
MODE: Final = 'remux'
AUDIO_BITRATE: Final = '192k'

_SENTENCES: Final = {
    'source_unreadable': 'the original video could not be read',
    'unsupported_input': 'the original video is in a form the server cannot convert',
    'out_of_space': 'there was no room to prepare the video',
    'timeout': 'preparing the video took too long',
    'encoder_unavailable': 'the media service cannot convert video here',
    'cancelled': 'preparing the video was cancelled',
}


class _Store(Protocol):
    def local_path_for(self, key: str, *, write: bool = False) -> Path: ...

    def reserve_path(self, key: str) -> Path: ...

    def commit(self, part_key: str, final_key: str) -> None: ...

    def delete_prefix(self, prefix: str) -> int: ...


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


def _folder_bytes(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


class _Progress:
    """Throttled writes of the playable seconds and the bytes of the part file, from the thread
    that reads ffmpeg's output; a row that no longer prepares stops the run."""

    def __init__(self, ctx: JobContext, playable_key: int, part: Path) -> None:
        self._ctx = ctx
        self._key = playable_key
        self._part = part
        self._loop = asyncio.get_running_loop()
        self._last = time.monotonic()
        self.row_gone = False

    def __call__(self, seconds: float) -> None:
        now = time.monotonic()
        if now - self._last < PROGRESS_EVERY_S:
            return
        self._last = now
        written = asyncio.run_coroutine_threadsafe(
            self._write(seconds, _folder_bytes(self._part)), self._loop
        )
        try:
            if not written.result(timeout=_PROGRESS_WRITE_WAIT_S):
                self.row_gone = True
        except concurrent.futures.TimeoutError:  # progress is advisory: skip this write
            written.cancel()

    async def _write(self, seconds: float, size_bytes: int) -> bool:
        async with self._ctx.session() as session:
            return await repo.set_progress(session, self._key, seconds, size_bytes)

    def stop_requested(self) -> bool:
        return self.row_gone or self._ctx.cancelled()


async def _finish(
    ctx: JobContext, playable_key: int, store: _Store, folder: str, reason: str | None, **ready: Any
) -> None:
    """Store the outcome; a failure removes the folder first, so no bytes outlive a failed row.

    A success the row no longer takes (it was replaced while the job ran) removes the folder too:
    nothing else knows it.
    """
    if reason is not None:
        await asyncio.to_thread(store.delete_prefix, folder)
    stored = True
    async with ctx.session() as session:
        if reason is None:
            stored = await repo.set_ready(session, playable_key, ready['ready_s'], ready['bytes'])
        else:
            await repo.set_failed(session, playable_key, reason)
    if not stored:
        await asyncio.to_thread(store.delete_prefix, folder)


def _failure(reason: str) -> JobFailedError:
    return JobFailedError(reason, _SENTENCES[reason])


async def _convert(
    ctx: JobContext,
    playable: repo.JobPlayable,
    folder: str,
    store: _Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> dict[str, Any]:
    try:
        src = store.local_path_for(playable.path)
    except (RootNotConfiguredError, ValueError, OSError):
        raise _failure('source_unreadable') from None
    if playable.source_state != 'present' or not src.is_file():
        raise _failure('source_unreadable')
    final_key = video_keys.remux_file(folder)
    part = store.reserve_path(video_keys.remux_part_file(folder))
    argv = remux_argv(playable.facts, src, part)
    progress = _Progress(ctx, playable.playable_key, part)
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
        raise _failure(
            ffmpeg.classify(
                result.returncode, result.stderr_tail, result.timed_out, result.cancelled
            )
        )
    store.commit(video_keys.remux_part_file(folder), final_key)
    return {
        'bytes': _folder_bytes(store.local_path_for(final_key)),
        'ready_s': playable.facts.duration_s or 0.0,
    }


async def execute(
    ctx: JobContext,
    *,
    project_key: int,
    store: _Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run,
) -> dict[str, Any]:
    """Prepare the remux the job was started for and store the row's outcome.

    A refusal is a failed row with a closed reason and a failed job; the ffmpeg text only goes to
    the log. A cancel (a project delete) removes the folder and ends the job quietly.
    """
    video_id = _video_id(ctx)
    async with ctx.session() as session:
        playable = await repo.get_for_job(session, _project(ctx), video_id, MODE, ctx.job_id)
    if playable is None:
        return {'skipped': 'the row of this job was replaced'}
    folder = video_keys.playable_folder(project_key, video_id, MODE, playable.playable_key)
    try:
        outcome = await _convert(ctx, playable, folder, store, run_ffmpeg)
    except JobFailedError as failed:
        reason = failed.code
        await _finish(ctx, playable.playable_key, store, folder, reason)
        if reason == 'cancelled':
            return {'cancelled': True}
        raise
    except ffmpeg.InputRefusedError as refused:
        await _finish(ctx, playable.playable_key, store, folder, refused.reason)
        raise _failure(refused.reason) from None
    except ffmpeg.FfmpegUnavailableError:
        await _finish(ctx, playable.playable_key, store, folder, 'encoder_unavailable')
        raise _failure('encoder_unavailable') from None
    except OSError as exc:
        reason = 'out_of_space' if exc.errno == errno.ENOSPC else 'source_unreadable'
        await _finish(ctx, playable.playable_key, store, folder, reason)
        raise _failure(reason) from None
    await _finish(ctx, playable.playable_key, store, folder, None, **outcome)
    return outcome


def _project(ctx: JobContext) -> uuid.UUID:
    if ctx.project_id is None:
        raise ValueError('a remux belongs to a project')
    return ctx.project_id


def _video_id(ctx: JobContext) -> uuid.UUID:
    import uuid

    return uuid.UUID(str(ctx.params['video_id']))


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_remux``."""
    from src.config.project_context import current_project_key

    async with bound_job_project(ctx):
        return await execute(
            ctx,
            project_key=current_project_key(),
            store=build_rooted_store(storage_root_paths()),
        )
