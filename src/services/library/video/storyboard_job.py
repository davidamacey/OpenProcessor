"""The storyboard job (kind ``library_video_storyboard``): the JPEG sheets of a video's scrubbing previews and the
``library_videos.storyboard`` value that says what was written.

One ffmpeg child reads the video's key frames only and tiles them: ``-skip_frame nokey`` before the input makes the
decoder discard every frame but the key frames (ffmpeg-codecs, "skip_frame"), ``fps=1/<interval>`` then keeps one
frame per tile slot from the file's start (``start_time=0``, so tile ``n`` matches cue ``n`` even when the picture
starts after the sound), duplicating the key frame before a slot when key frames are further apart than the interval
(ffmpeg-filters, "fps"; ``eof_action=pass`` keeps the last key frame, which ``fps`` alone drops when a short video has
one), ``tpad=stop_mode=clone`` after the last key frame so the slots up to the video's end are filled (ffmpeg-filters,
"tpad"; the key frame before the end is up to a GOP earlier), ``scale`` makes a tile, and ``tile=10x10`` packs 100 tiles into one sheet (ffmpeg-filters,
"tile": its own example reads ``-skip_frame nokey`` with ``-fps_mode passthrough``). The image2 muxer writes
``<n>.jpg.part`` from ``-start_number 0`` (ffmpeg-formats, "image2"); each finished sheet is committed to its final
key, so a reader sees a whole sheet or none.

The grid (tile size, interval, count) is :func:`storyboard_files.layout`; the value recorded is that grid and the
keys the job wrote, and the track a client reads is built from the value (``storyboard_files.recorded``), so a job
that wrote fewer sheets than the grid needs records nothing and fails. A video that already has a storyboard of the
grid its facts give now, made under the current ``STORYBOARD_VERSION``, is left alone; one recorded for another grid
(the scan stored other facts since) or by an older method is forgotten, written again over its sheets, and its extra
sheets removed. The key frames are decoded on NVDEC (this job runs on the remux worker, which holds the media card
for it: compose `MEDIA_GPU_ID`, and its start-up self-test says whether NVDEC works) with the transcode's CUDA chain: rotation, ``tonemap_cuda`` for HDR and ``scale_cuda`` to the tile,
and the frames are copied back once, at tile size, for the ``tile`` filter and ffmpeg's ``mjpeg`` encoder (ffmpeg has no
JPEG encoder on the card). A stream the card cannot decode (ProRes, 4:2:2) or a worker with no proven NVDEC takes the
software chain (:func:`sheet_filter`: ``tonemapx``, jellyfin-ffmpeg's SIMD tone map, in the image the worker runs;
``Dockerfile`` ``ffmpeg-fetch``; ``tests/docker/test_render_image_licence.py`` fails when a build lacks it), and the
job's result records ``decoder: cpu`` with the reason (:func:`gpu_media.record`).
"""

from __future__ import annotations

import asyncio
import errno
import logging
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.queue import TaskQueues
from src.config.storage import storage_root_paths
from src.db.repos import library_video_reads as reads
from src.db.repos.library_videos import set_storyboard
from src.domain import video_keys
from src.domain.video_analysis import (
    STORYBOARD_SHEET_COLUMNS,
    STORYBOARD_SHEET_ROWS,
    STORYBOARD_VERSION,
)
from src.domain.video_codec import facts_of_row
from src.services.jobs.bound import bound_job_project
from src.services.library.job_scratch import STORE_ERRORS
from src.services.library.video import ffmpeg, gpu_media, job_common, transcode
from src.services.library.video.storyboard_files import Layout, is_current, layout, recorded


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable
    from pathlib import Path

    from src.domain.video_codec import VideoFacts
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

KIND: Final = 'library_video_storyboard'
SOFT_LIMIT_S: Final = 30 * 60
LIMIT_MARGIN_S: Final = 120
#: Seconds the last key frame is held after the stream ends: a video's last key frame is at most a GOP before its end,
#: and the slots between them are filled with it. ``-frames:v`` stops the run at the last sheet the grid needs.
TAIL_HOLD_S: Final = 120
#: JPEG quality of a sheet (ffmpeg's mjpeg ``-q:v``: 2 best, 31 worst).
JPEG_QUALITY: Final = '5'
_PART: Final = '.part'


def _slots(grid: Layout) -> str:
    """One frame per tile slot, the last key frame held to the video's end. The slots count from the file's start
    (``start_time=0``: ffmpeg's input timestamps start at the file's start time, and a picture that starts after its
    sound starts later), so tile ``n`` is the frame the player shows at cue ``n``, the first frame before it starts."""
    return (
        f'tpad=stop_mode=clone:stop_duration={TAIL_HOLD_S},'
        f'fps=fps=1/{grid.interval_s:.6f}:start_time=0:eof_action=pass'
    )


_TILE: Final = f'setsar=1,tile={STORYBOARD_SHEET_COLUMNS}x{STORYBOARD_SHEET_ROWS}'


def sheet_filter(grid: Layout, facts: VideoFacts, *, hardware: bool) -> str:
    """The ``-vf`` chain of one sheet.

    ``hardware``: NVDEC's frames stay on the card through the transcode's chain (colour tags, rotation, the HDR tone
    map to SDR with ``tonemap_cuda``, ``scale_cuda`` to the tile) and are copied back once, at tile size, for the CPU's
    ``tile`` filter (no ffmpeg filter tiles on the card).

    Otherwise (the recorded software decode): an HDR source is tagged first, and tone-mapped after the scale
    (``tonemapx`` maps 160 px tiles, not the decoded key frame), so a tile looks SDR; an SDR source's chain has no
    colour step."""
    if hardware:
        on_card = transcode.video_filter(
            facts, hardware_decode=True, size_of=lambda _f: (grid.tile_w, grid.tile_h)
        )
        return f'{on_card},hwdownload,format=yuv420p,{_slots(grid)},{_TILE}'
    hdr = transcode.hdr_params(facts)
    tone_map = f'tonemapx=format=yuv420p:{transcode.TONEMAP_OPTIONS},' if hdr else ''
    return f'{hdr + "," if hdr else ""}{_slots(grid)},scale={grid.tile_w}:{grid.tile_h},{tone_map}{_TILE}'


def storyboard_argv(
    facts: VideoFacts, grid: Layout, src: Path, out_dir: Path, *, nvdec: bool
) -> list[str]:
    """The ffmpeg argv that writes ``grid.sheets`` sheets to ``out_dir/<n>.jpg.part`` (``n`` from 0).

    The key frames are decoded on NVDEC when this worker proved it and the card takes the stream
    (:func:`gpu_media.plan_decode`); the JPEG is written by ffmpeg's ``mjpeg`` encoder on the CPU, because ffmpeg has
    no JPEG encoder on the card (``mjpeg_nvenc`` does not exist), and a sheet is one small picture per ten by ten tiles.
    ``-frames:v`` bounds the output to the sheets the grid needs; ``-fps_mode passthrough`` keeps the muxer from
    duplicating sheets to a frame rate (the tile filter's documented example).

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    decode, source = transcode.source_options(facts, nvdec)
    return [
        '-y',
        *(source if decode.hardware else []),
        '-skip_frame', 'nokey',
        *ffmpeg.input_args(facts.container, src),
        '-map', '0:v:0', '-an', '-sn', '-dn',
        *(['-noautoscale'] if decode.hardware else []),
        '-vf', sheet_filter(grid, facts, hardware=decode.hardware),
        '-fps_mode', 'passthrough', '-frames:v', str(grid.sheets),
        '-c:v', 'mjpeg', '-q:v', JPEG_QUALITY,
        '-f', 'image2', '-start_number', '0',
        str(out_dir / f'%d.jpg{_PART}'),
    ]  # fmt: skip


def stored_value(grid: Layout, keys: list[str]) -> dict[str, Any]:
    """The ``library_videos.storyboard`` value: the method's version, the grid and the sheet keys written, in sheet order."""
    return {
        'version': STORYBOARD_VERSION,
        'interval_s': grid.interval_s,
        'tile_w': grid.tile_w,
        'tile_h': grid.tile_h,
        'tiles': grid.tiles,
        'sheets': keys,
    }


async def _write_sheets(
    ctx: JobContext,
    video: dict[str, Any],
    facts: VideoFacts,
    grid: Layout,
    *,
    project_key: int,
    image_id: uuid.UUID,
    nvdec: bool,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> list[str]:
    store = build_rooted_store(storage_root_paths())
    finals = [video_keys.storyboard_file(project_key, image_id, n) for n in range(grid.sheets)]
    parts = [key + _PART for key in finals]
    out_dir = store.reserve_path(parts[0]).parent
    try:
        async with job_common.source_file(store, video['path'], video['source_state']) as src:
            result = await asyncio.to_thread(
                lambda: run_ffmpeg(
                    storyboard_argv(facts, grid, src, out_dir, nvdec=nvdec),
                    timeout_s=SOFT_LIMIT_S - LIMIT_MARGIN_S,
                    cancelled=ctx.cancelled,
                )
            )
        if not result.ok:
            logger.warning(
                'storyboard_failed job_id=%s returncode=%s stderr=%s',
                ctx.job_id,
                result.returncode,
                result.stderr_tail[-500:],
            )
            raise job_common.failure(
                ffmpeg.classify(
                    result.returncode, result.stderr_tail, result.timed_out, result.cancelled
                )
            )
        if not all(store.reserve_path(part).is_file() for part in parts):
            logger.warning('storyboard_short job_id=%s sheets=%s', ctx.job_id, grid.sheets)
            raise job_common.failure('unsupported_input')
        for part, final in zip(parts, finals, strict=True):
            await asyncio.to_thread(store.commit, part, final)
    except BaseException:
        await asyncio.to_thread(
            store.delete_prefix, video_keys.storyboard_folder(project_key, image_id)
        )
        raise
    finally:
        await asyncio.to_thread(job_common.drop_scratch_file, store, out_dir)
    return finals


async def _drop_sheets(keys: list[str]) -> None:
    """Remove the sheets of a storyboard made for another grid that the new grid did not write again (its
    sheets are numbered from 0, so a key never prefixes another sheet's)."""
    store = build_rooted_store(storage_root_paths())
    for key in keys:
        await asyncio.to_thread(store.delete_prefix, key)


async def execute(
    ctx: JobContext, *, run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run
) -> dict[str, Any]:
    """Write the sheets of the video the job names and record them; a video that is gone, locked or in the
    trash, or that already has the storyboard of the grid its facts give now, is skipped.

    Raises:
        src.domain.job_failure.JobFailedError: ffmpeg failed or the original could not be read (a closed reason).
    """
    async with bound_job_project(ctx) as project:
        image_id = job_common.image_id_of(ctx)
        async with ctx.session() as session:
            video = await reads.video_by_image_id(session, project, image_id)
        if video is None:
            return {'skipped': 'the library holds no such video'}
        facts = facts_of_row(video)
        grid = layout(facts)
        made = recorded(video['storyboard'])
        if made is not None and made[0] == grid and is_current(video['storyboard']):
            return {'skipped': 'the storyboard is already made'}
        if grid is None:
            raise job_common.failure('unsupported_input')
        if made is not None:
            # a track built from the old grid names the wrong tiles, and a failed run removes the sheets
            async with ctx.session() as session:
                await set_storyboard(session, project, video['video_key'], None)
        nvdec = await transcode.nvdec_proven(ctx, TaskQueues.MEDIA_REMUX)
        try:
            keys = await _write_sheets(
                ctx,
                dict(video),
                facts,
                grid,
                project_key=current_project_key(),
                image_id=image_id,
                nvdec=nvdec,
                run_ffmpeg=run_ffmpeg,
            )
        except ffmpeg.InputRefusedError as refused:
            raise job_common.failure(refused.reason) from None
        except ffmpeg.FfmpegUnavailableError:
            raise job_common.failure('encoder_unavailable') from None
        except OSError as exc:
            reason = 'out_of_space' if exc.errno == errno.ENOSPC else 'source_unreadable'
            raise job_common.failure(reason) from None
        except STORE_ERRORS as exc:
            logger.warning('storyboard_store_unavailable error=%s', type(exc).__name__)
            raise job_common.failure('store_unavailable') from None
        async with ctx.session() as session:
            await set_storyboard(session, project, video['video_key'], stored_value(grid, keys))
        if made is not None:
            await _drop_sheets([k for k in made[1] if k not in keys])
        media = gpu_media.record('storyboard', decode=gpu_media.plan_decode(facts, nvdec))
        return {'sheets': len(keys), 'tiles': grid.tiles, **media}


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_storyboard``."""
    return await execute(ctx)
