"""A saved copy of a video's trim or highlight: the request, the job that cuts it, its state and its download
(chapter 14, D10 and D11).

The copy is a new file in the store's ``exports`` kind, never a change to the original: ffmpeg seeks the input to
the span's start (``-ss`` before ``-i``, which with a re-encode is frame-accurate: ffmpeg's "-ss position (input/
output)" page) and stops after the span's length, writes H.264 and AAC with the index first (``+faststart``). The
card's NVENC encoder is tried first when this worker proved one; NVENC that cannot open a session, or a worker
that proved none, falls back to ``libx264`` on the CPU, the way the memory render does
(:mod:`~src.services.library.video.gpu_media`, which also decodes on NVDEC where the card takes the stream); the result
records the encoder, the decoder and the reason of each CPU fallback. HDR is tone-mapped to SDR like every transcode (D9).

The file's key names the source and the span (``exports/video-clips/<video id>/<source>/<start ms>-<end ms>.mp4``),
so its existence is the proof the copy of that span was made: nothing else is stored. The state of a video's copy is
read from the key's file and the video's newest clip job (``video_clip_reads``); an older copy of the same source is
removed when a new one is made. The original is only read.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import errno
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.queue import TaskQueues
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    library_video_reads as reads,
    video_clip_reads,
    video_trim_reads,
    worker_liveness,
)
from src.db.session import async_session_factory, project_tx
from src.domain import job_states, video_words
from src.domain.storage_keys import make_key, parse_key, store_kind_key
from src.domain.stored_file import StoredFile
from src.domain.video_codec import VideoFacts, facts_of_row
from src.domain.wire_ids import to_wire
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_video_analysis import ClipSource, VideoClipRequest, VideoClipState
from src.services.curation.image_facts import stored_file_name
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import query
from src.services.library.job_scratch import STORE_ERRORS
from src.services.library.render.ffmpeg_graph import AUDIO_BITRATE
from src.services.library.video import ffmpeg, gpu_media, highlights, job_common, transcode
from src.services.library.video.trims import range_refused


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from src.services.library.video.gpu_media import Encoder
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

KIND: Final = 'library_video_clip'
LABEL: Final = 'Saved copy of a video'
SOFT_LIMIT_S: Final = 30 * 60
LIMIT_MARGIN_S: Final = 120
EXPORTS: Final = 'exports'
FOLDER: Final = 'video-clips'
MEDIA_TYPE: Final = 'video/mp4'
SOURCES: Final[tuple[ClipSource, ...]] = ('trim', 'highlight')
_PART: Final = '.part'
_WAITING: Final = frozenset({job_states.QUEUED, job_states.PAUSED, job_states.INTERRUPTED})
_RUNNING: Final = frozenset({job_states.RUNNING, job_states.CANCELLING})
_DONE_NOTHING: Final = frozenset({job_states.COMPLETED, job_states.COMPLETED_WITH_ERRORS})


class ClipStore(job_common.Store, Protocol):
    """The rooted store as the clip job uses it: the preparation jobs' part, and whether a key is there and what
    lies under a folder."""

    def exists(self, key: str) -> bool: ...

    def list_prefix(self, prefix: str) -> list[str]: ...


# --- the pure parts ----------------------------------------------------------------------------


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def clip_folder(project_key: int, image_id: uuid.UUID, source: str) -> str:
    """``store/projects/<key>/derived/exports/video-clips/<video id>/<source>``: the copies of one source."""
    return store_kind_key(str(project_key), EXPORTS, FOLDER, to_wire(image_id), source)


def clip_key(
    project_key: int, image_id: uuid.UUID, source: str, start_s: float, end_s: float
) -> str:
    """The key of the copy of ``source`` over ``start_s`` to ``end_s``; the span is in its name."""
    parsed = parse_key(clip_folder(project_key, image_id, source))
    return make_key(parsed.root, *parsed.parts, f'{_ms(start_s)}-{_ms(end_s)}.mp4')


def _cpu_filter(facts: VideoFacts) -> str:
    """The software chain: an HDR stream is tagged and tone-mapped to SDR (``tonemapx``, the storyboard's filter), any
    other is converted to 8-bit 4:2:0. The display rotation is applied by ffmpeg's own autorotate."""
    hdr = transcode.hdr_params(facts)
    if hdr:
        return f'{hdr},tonemapx=format=yuv420p:{transcode.TONEMAP_OPTIONS}'
    return 'format=yuv420p'


def clip_argv(
    facts: VideoFacts,
    src: Path,
    dst: Path,
    start_s: float,
    end_s: float,
    *,
    encoder: Encoder,
    nvdec: bool,
) -> list[str]:
    """The ffmpeg argv that writes ``end_s - start_s`` seconds from ``start_s`` to ``dst`` as H.264 and AAC.

    ``encoder`` ``hardware`` runs the card's chain of the transcode (decode on NVDEC where it can, rotation and tone
    map on the card, the source's size kept) and ``h264_nvenc``; ``cpu`` runs ``libx264`` on a CPU filter chain, its
    frames still decoded by NVDEC where the card takes the stream (:func:`gpu_media.plan_decode`).

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    if encoder == 'hardware':
        decode, source = transcode.source_options(facts, nvdec)
        video = transcode.video_filter(
            facts, hardware_decode=decode.hardware, size_of=lambda _f: None
        )
    else:
        decode = gpu_media.plan_decode(facts, nvdec, frames='system')
        source = [*decode.options]
        video = _cpu_filter(facts)
    return [
        '-y',
        *source,
        '-ss', f'{max(0.0, start_s):.3f}',
        *ffmpeg.input_args(facts.container, src),
        '-t', f'{end_s - start_s:.3f}',
        '-map', '0:v:0', '-map', '0:a:0?', '-sn', '-dn',
        *(['-noautoscale'] if encoder == 'hardware' and decode.hardware else []),
        '-vf', video,
        *gpu_media.render_args(encoder),
        '-c:a', 'aac', '-b:a', AUDIO_BITRATE,
        '-movflags', '+faststart', '-f', 'mp4', str(dst),
    ]  # fmt: skip


# --- the job -----------------------------------------------------------------------------------


async def _encoder_for(ctx: JobContext) -> tuple[Encoder, bool]:
    """``(encoder, nvdec)`` this worker proved: NVENC when its capability row says so, else the CPU."""
    async with ctx.session() as session:
        nvenc = await worker_liveness.live_capable(session, TaskQueues.MEDIA_TRANSCODE, 'nvenc')
        nvdec = await worker_liveness.live_capable(session, TaskQueues.MEDIA_TRANSCODE, 'nvdec')
    return ('hardware' if nvenc else 'cpu'), nvdec


async def _cut(
    ctx: JobContext,
    store: ClipStore,
    video: Mapping[str, Any],
    facts: VideoFacts,
    final_key: str,
    span: tuple[float, float],
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> dict[str, str | None]:
    """Run ffmpeg into ``<final>.part`` and commit it; NVENC that cannot start is tried once on the CPU. What
    wrote the copy (:func:`gpu_media.record`)."""
    encoder, nvdec = await _encoder_for(ctx)
    attempts: list[Encoder] = ['cpu'] if encoder == 'cpu' else ['hardware', 'cpu']
    part_key = final_key + _PART
    reason = 'encoder_unavailable'
    async with job_common.source_file(store, video['path'], video['source_state']) as src:
        part = store.reserve_path(part_key)
        try:
            for kind in attempts:
                argv = clip_argv(facts, src, part, *span, encoder=kind, nvdec=nvdec)
                result = await asyncio.to_thread(
                    run_ffmpeg,
                    argv,
                    timeout_s=SOFT_LIMIT_S - LIMIT_MARGIN_S,
                    cancelled=ctx.cancelled,
                )
                if result.ok:
                    await asyncio.to_thread(store.commit, part_key, final_key)
                    return gpu_media.record(
                        'clip',
                        encoder=gpu_media.encoder_used(encoder, kind),
                        decode=gpu_media.plan_decode(facts, nvdec),
                    )
                logger.warning(
                    'video_clip_failed job_id=%s encoder=%s returncode=%s stderr=%s',
                    ctx.job_id,
                    kind,
                    result.returncode,
                    result.stderr_tail[-500:],
                )
                reason = ffmpeg.classify(
                    result.returncode, result.stderr_tail, result.timed_out, result.cancelled
                )
                if reason != 'encoder_unavailable':
                    break
        finally:
            await asyncio.to_thread(job_common.drop_scratch_file, store, part)
    raise job_common.failure(reason)


def _drop_older(store: ClipStore, folder: str, keep: str) -> None:
    """Remove the other copies of the same source (an earlier span); blocking."""
    for key in store.list_prefix(folder):
        if key != keep:
            store.delete_prefix(key)


def _span_of(params: Mapping[str, Any]) -> tuple[ClipSource, float, float]:
    source = params.get('source')
    if source not in SOURCES:
        raise job_common.failure('unsupported_input')
    return source, float(params['start_s']), float(params['end_s'])


async def execute(
    ctx: JobContext,
    *,
    project: uuid.UUID,
    project_key: int,
    store: ClipStore,
    run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run,
) -> dict[str, Any]:
    """Cut the span ``params`` name of the video ``params['image_id']`` names into the exports kind. A copy that
    already exists is left as it is; a video that is gone, trashed or locked is skipped.

    Raises:
        JobFailedError: the span is not one the video holds, ffmpeg failed or the original could not be read (a
            closed reason).
    """
    image_id = job_common.image_id_of(ctx)
    source, start_s, end_s = _span_of(ctx.params)
    async with ctx.session() as session:
        video = await reads.video_by_image_id(session, project, image_id)
    if video is None:
        return {'skipped': 'the library holds no such video'}
    if range_refused(start_s, end_s, video['duration_s']):
        raise job_common.failure('unsupported_input')
    final = clip_key(project_key, image_id, source, start_s, end_s)
    if await asyncio.to_thread(store.exists, final):
        return {'skipped': 'the copy is already saved', 'key': final}
    try:
        media = await _cut(
            ctx, store, video, facts_of_row(video), final, (start_s, end_s), run_ffmpeg
        )
        await asyncio.to_thread(
            _drop_older, store, clip_folder(project_key, image_id, source), final
        )
    except ffmpeg.InputRefusedError as refused:
        raise job_common.failure(refused.reason) from None
    except ffmpeg.FfmpegUnavailableError:
        raise job_common.failure('encoder_unavailable') from None
    except OSError as exc:
        reason = 'out_of_space' if exc.errno == errno.ENOSPC else 'source_unreadable'
        raise job_common.failure(reason) from None
    except STORE_ERRORS as exc:
        logger.warning('video_store_unavailable job_id=%s error=%s', ctx.job_id, type(exc).__name__)
        raise job_common.failure('store_unavailable') from None
    return {'key': final, 'duration_s': end_s - start_s, **media}


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_clip``: bind the project, build the store, run :func:`execute`."""
    async with bound_job_project(ctx) as project:
        return await execute(
            ctx,
            project=project,
            project_key=current_project_key(),
            store=build_rooted_store(storage_root_paths()),
        )


# --- the request, the state and the download ---------------------------------------------------


@dataclass(frozen=True)
class Copy:
    """What a video's copy is: its state, the source and span it is for and, when done, its key."""

    state: str
    source: ClipSource | None = None
    start_s: float | None = None
    end_s: float | None = None
    key: str | None = None


def _refused(status: int, code: str, words: str) -> RequestRejectedError:
    return RequestRejectedError(status, {'error': code, 'message': words})


async def _span_for(
    session: Any, project: uuid.UUID, video: Mapping[str, Any], source: ClipSource
) -> tuple[float, float] | None:
    """The span a copy of ``source`` would hold now: the folded trim, or the highlight the created rules keep."""
    if source == 'trim':
        stored = await video_trim_reads.trim_of(session, project, video['photo_key'])
        return None if stored is None else (float(stored['start_s']), float(stored['end_s']))
    scope = await query.library_scope(session, project, positions=False)
    found = await highlights.highlight_view(session, project, scope, video['photo_key'])
    return None if found is None else (found.start_s, found.end_s)


async def request_copy(
    project: uuid.UUID, image_id: uuid.UUID, body: VideoClipRequest
) -> JobRefWire | None:
    """Start the job that saves a copy of the video's trim or highlight; ``None`` for a video this library does
    not show.

    Raises:
        RequestRejectedError: 409 ``clip_no_trim`` / ``clip_no_highlight`` when there is nothing to copy; 422
            ``video_trim_range`` when the span no longer fits the video; 409 ``job_busy`` while a copy of this
            video is being made.
    """
    async with async_session_factory()() as session, project_tx(session, project):
        video = await reads.video_by_image_id(session, project, image_id)
        span = None if video is None else await _span_for(session, project, video, body.source)
    if video is None:
        return None
    if span is None:
        code = 'clip_no_trim' if body.source == 'trim' else 'clip_no_highlight'
        raise _refused(409, code, video_words.CLIP_NOTHING_WORDS[body.source])
    if range_refused(*span, video['duration_s']):
        raise _refused(422, 'video_trim_range', video_words.TRIM_RANGE_WORDS)
    minute = dt.datetime.now(dt.UTC).strftime('%Y%m%d%H%M')
    async with async_session_factory()() as session:
        started = await start_job(
            session,
            KIND,
            project,
            params={
                'image_id': to_wire(image_id),
                'source': body.source,
                'start_s': span[0],
                'end_s': span[1],
            },
            requested_by='api',
            idempotency_key=f'{KIND}:{to_wire(image_id)}:{body.source}:{_ms(span[0])}:{_ms(span[1])}:{minute}',
        )
    return JobRefWire(kind=KIND, kind_label=LABEL, id=str(started.job.id), label=LABEL)


async def _wanted(
    session: Any, project: uuid.UUID, video: Mapping[str, Any], job: video_clip_reads.ClipJob | None
) -> list[tuple[ClipSource, float, float]]:
    """The copies that may be the video's: the newest job's, then the trim's and the highlight's now."""
    found: list[tuple[ClipSource, float, float]] = []
    if (
        job is not None
        and job.source in SOURCES
        and job.start_s is not None
        and job.end_s is not None
    ):
        found.append((job.source, job.start_s, job.end_s))
    for source in SOURCES:
        span = await _span_for(session, project, video, source)
        if span is not None and (source, *span) not in found:
            found.append((source, *span))
    return found


def _asked(job: video_clip_reads.ClipJob, state: str, key: str | None = None) -> Copy:
    source = next((s for s in SOURCES if s == job.source), None)
    return Copy(state, source, job.start_s, job.end_s, key)


async def _copy_of(
    project: uuid.UUID, image_id: uuid.UUID
) -> tuple[Mapping[str, Any], Copy] | None:
    """The video and what its copy is now. A running or waiting job answers first; else the first of the newest
    job's span, the trim and the highlight whose file exists is the done copy; else the newest job's failure."""
    async with async_session_factory()() as session, project_tx(session, project):
        video = await reads.video_by_image_id(session, project, image_id)
        if video is None:
            return None
        job = await video_clip_reads.latest_job(session, project, KIND, to_wire(image_id))
        wanted = await _wanted(session, project, video, job)
    if job is not None and job.status in _WAITING | _RUNNING:
        return video, _asked(job, 'running' if job.status in _RUNNING else 'waiting')
    store = build_rooted_store(storage_root_paths())
    project_key = current_project_key()
    for source, start_s, end_s in wanted:
        key = clip_key(project_key, image_id, source, start_s, end_s)
        if await asyncio.to_thread(store.exists, key):
            return video, Copy('done', source, start_s, end_s, key)
    if job is not None and job.status not in _DONE_NOTHING:
        return video, _asked(job, 'failed')
    return video, Copy('none')


async def copy_state(
    project: uuid.UUID, image_id: uuid.UUID, file_url: str
) -> VideoClipState | None:
    """``GET {L}/videos/{image_id}/clip``: where the video's saved copy stands; ``None`` for a video this library
    does not show. ``file_url`` is the download route, served once the copy is done."""
    found = await _copy_of(project, image_id)
    if found is None:
        return None
    _, copy = found
    return VideoClipState(
        state=copy.state,
        source=copy.source,
        file_url=file_url if copy.state == 'done' else None,
        duration_s=None
        if copy.start_s is None or copy.end_s is None
        else copy.end_s - copy.start_s,
        words=video_words.CLIP_STATE_WORDS[copy.state],
    )


async def copy_file(project: uuid.UUID, image_id: uuid.UUID) -> StoredFile | None:
    """The saved copy as a download, or ``None`` for a video this library does not show or one with no finished
    copy. The route names the file; the front sends it."""
    found = await _copy_of(project, image_id)
    if found is None or found[1].key is None:
        return None
    video, copy = found
    from src.core.store_response import content_disposition

    stem = stored_file_name(video['source_identifier'], video['path']).rsplit('.', 1)[0] or 'video'
    name = f'{stem} ({video_words.CLIP_FILE_WORDS[copy.source or "trim"]}).mp4'
    return StoredFile(found[1].key, MEDIA_TYPE, {'content-disposition': content_disposition(name)})
