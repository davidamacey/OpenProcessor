"""The one-file MP4 a preparation job writes: the shell the analysis copy and the hover preview share.

ffmpeg writes ``<final>.part`` (reserved in the store, in the scratch root for a bucket), the part is committed
to its final key when ffmpeg ends well, and the scratch file is removed whatever happens. A failure is the closed
reason :func:`ffmpeg.classify` gives; ffmpeg's text goes to the log only.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from src.services.library.video import ffmpeg, job_common


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from src.db.repos import video_playables as repo
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)


async def write_mp4(
    ctx: JobContext,
    playable: repo.JobPlayable,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
    *,
    final_key: str,
    argv_of: Callable[[Path, Path], list[str]],
    timeout_s: float,
    label: str,
) -> int:
    """Run ffmpeg with ``argv_of(source, part)``, commit the part to ``final_key`` and answer its size in bytes.

    Raises:
        JobFailedError: ffmpeg failed (a closed reason), or the original could not be read.
    """
    part_key = final_key + '.part'
    async with job_common.source_file(store, playable.path, playable.source_state) as src:
        part = store.reserve_path(part_key)
        try:
            progress = job_common.Progress(
                ctx, playable.playable_key, lambda seconds: (seconds, job_common.path_bytes(part))
            )
            result = await asyncio.to_thread(
                lambda: run_ffmpeg(
                    argv_of(src, part),
                    timeout_s=timeout_s,
                    on_progress=progress,
                    cancelled=progress.stop_requested,
                )
            )
            if not result.ok:
                logger.warning(
                    '%s_failed job_id=%s returncode=%s stderr=%s',
                    label,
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
    return size
