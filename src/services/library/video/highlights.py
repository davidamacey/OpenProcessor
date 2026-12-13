"""A video's highlight: the span the app chose (3 to 15 seconds), as the job writes it and the video page serves it.

The job (kind ``library_video_highlight``, queued after a video's analysis) reads what the analysis stored (the
sampled frames, the faces in them, the object tracks), measures the loudness of the sound with one ffmpeg child
(``ebur128=metadata=1`` into ``ametadata=mode=print:file=``: ffmpeg's runner keeps only a 64 KiB stderr tail and
its stdout is the progress pipe, so the values leave through a file in the job's scratch folder) and gives them,
with the caption cues and the library's blur limit, to :func:`src.domain.video_highlight.choose_span`. A highlight
is a created output: no highlight is chosen for a video a created rule leaves out (a person excluded at ``block`` or ``hide`` level, an unprocessed video while a person
rule exists, the locked folder), and one chosen earlier is dropped when the job runs again after such a rule. The
video page serves the highlight only while the rules keep the video.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import re
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import (
    library_video_reads,
    video_highlight_reads as reads,
    video_highlights as writer,
    video_object_reads,
    video_signal_reads,
)
from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.domain import video_highlight
from src.domain.job_failure import JobFailedError
from src.domain.video_words import HIGHLIGHT_REASON_WORDS, highlight_words
from src.schemas.curation.library_video_analysis import MAX_HIGHLIGHT_REASONS, VideoHighlight
from src.services.jobs.bound import bound_job_project
from src.services.library import culling_profile, query
from src.services.library.exclusion_filters import created_photo_keys
from src.services.library.job_scratch import STORE_ERRORS, scratch_folder
from src.services.library.video import ffmpeg, job_common


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

KIND: Final = 'library_video_highlight'
ANALYSER_KIND: Final = 'video_highlight'
SCRATCH_KIND: Final = 'video-highlight'
LOUDNESS_TIMEOUT_S: Final = 8 * 60
"""The audio of a video decoded once: under the kind's soft limit of 10 minutes, with room to store."""
_SAFE_PATH: Final = re.compile(r'[A-Za-z0-9_./-]+')
_ENDS_THE_JOB: Final = ('cancelled', 'timeout', 'out_of_space', 'encoder_unavailable')
"""Failures of the loudness run that say nothing about the sound: the job stops (a stream ffmpeg cannot decode
leaves the highlight to the pictures alone)."""


def highlight_wire(span: reads.HighlightSpan) -> VideoHighlight:
    """One stored span as served: the reason codes as sentences (a code with no sentence is left out)."""
    return VideoHighlight(
        start_s=span.start_s,
        end_s=span.end_s,
        score=span.score,
        reasons=[HIGHLIGHT_REASON_WORDS[r] for r in span.reasons if r in HIGHLIGHT_REASON_WORDS][
            :MAX_HIGHLIGHT_REASONS
        ],
        words=highlight_words(span.start_s, span.end_s),
    )


async def highlight_view(
    session: AsyncSession, project: uuid.UUID, scope: FilterScope, photo_key: int
) -> VideoHighlight | None:
    """The video's highlight, or ``None`` when none was chosen or the created rules leave the video out. The
    session is inside ``project_tx``."""
    found = (await reads.spans_of(session, project, [photo_key])).get(photo_key)
    if found is None or not await created_photo_keys(session, scope, [photo_key]):
        return None
    return highlight_wire(found)


# --- the job ---------------------------------------------------------------------------------


def loudness_argv(container: str | None, src: Path, out_file: Path) -> list[str]:
    """The ffmpeg argv that decodes the sound only and writes the momentary loudness (``lavfi.r128.M``, every
    100 ms) to ``out_file``: ``ebur128`` with ``metadata=1`` puts it into the frames' metadata and ``ametadata``
    in print mode with a ``key`` writes the matching pair to ``file`` (ffmpeg-filters, "ebur128" and "ametadata").

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
        ValueError: ``out_file`` has a character a filtergraph option would need escaped.
    """
    if not _SAFE_PATH.fullmatch(str(out_file)):
        raise ValueError('the loudness file must have a plain path')
    graph = f'ebur128=metadata=1,ametadata=mode=print:key=lavfi.r128.M:file={out_file}'
    return [
        '-y',
        *ffmpeg.input_args(container, src),
        '-vn', '-sn', '-dn', '-af', graph,
        '-f', 'null', '-',
    ]  # fmt: skip


def build_frames(
    rows: Sequence[video_signal_reads.FrameRow],
    faces: dict[int, video_signal_reads.FaceStats],
    tracks: Sequence[video_object_reads.ObjectTrack],
) -> list[video_highlight.Frame]:
    """The stored signals of each frame as the scorer reads them; an object is in view in a frame inside one
    of its track's span."""
    spans = sorted((t.start_s, t.end_s) for t in tracks)
    frames = []
    for row in rows:
        found = faces.get(row.video_frame_key)
        frames.append(
            video_highlight.Frame(
                t_s=row.t_s,
                segment_no=row.segment_no,
                quality=row.quality,
                motion=row.motion,
                face_area=None if found is None else found.face_area,
                open_share=None if found is None else found.open_share,
                object_seen=any(start <= row.t_s <= end for start, end in spans),
            )
        )
    return frames


async def _loudness(
    ctx: JobContext,
    store: job_common.Store,
    video: dict[str, Any],
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> list[tuple[float, float]]:
    """The momentary loudness of the video's sound, or no curve for a video with no sound or one whose sound
    ffmpeg cannot decode.

    Raises:
        JobFailedError: the run was cancelled, timed out, ran out of space or has no ffmpeg.
    """
    if not video['audio_codec']:
        return []
    async with (
        job_common.source_file(store, video['path'], video['source_state']) as src,
        scratch_folder(SCRATCH_KIND) as folder,
    ):
        out = folder / 'loudness.txt'
        argv = loudness_argv(video['container'], src, out)
        result = await asyncio.to_thread(
            lambda: run_ffmpeg(argv, timeout_s=LOUDNESS_TIMEOUT_S, cancelled=ctx.cancelled)
        )
        if not result.ok:
            reason = ffmpeg.classify(
                result.returncode, result.stderr_tail, result.timed_out, result.cancelled
            )
            logger.warning(
                'video_highlight_loudness_failed job_id=%s reason=%s stderr=%s',
                ctx.job_id,
                reason,
                result.stderr_tail[-500:],
            )
            if reason in _ENDS_THE_JOB:
                raise job_common.failure(reason)
            return []
        text = await asyncio.to_thread(out.read_text, 'utf-8', 'replace')
    return video_highlight.parse_momentary(text)


async def _ledger(
    ctx: JobContext, project: uuid.UUID, photo_key: int, state: str, reason: str | None = None
) -> None:
    async with ctx.session() as session:
        analyser = await get_or_create_analyser(
            session,
            kind=ANALYSER_KIND,
            name=ANALYSER_KIND,
            version=video_highlight.METHOD,
            params={},
        )
        await record_ledger(
            session, project, [LedgerEntry(photo_key, ANALYSER_KIND, analyser, state, reason)]
        )


async def _eligible(ctx: JobContext, project: uuid.UUID, photo_key: int) -> bool:
    async with ctx.session() as session:
        scope = await query.library_scope(session, project, positions=False)
        return bool(await created_photo_keys(session, scope, [photo_key]))


async def execute(
    ctx: JobContext,
    *,
    project: uuid.UUID,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run,
) -> dict[str, Any]:
    """Choose the highlight of the video ``params['image_id']`` names and store it; the answer says what was done.

    A video that is gone, trashed or locked is skipped; one a created rule leaves out gets no highlight (and loses
    one it had).

    Raises:
        JobFailedError: the sound could not be measured for a reason of the job (a closed reason).
    """
    image_id = job_common.image_id_of(ctx)
    async with ctx.session() as session:
        video = await library_video_reads.video_by_image_id(session, project, image_id)
    if video is None:
        return {'skipped': 'the library holds no such video'}
    photo_key = video['photo_key']
    if not await _eligible(ctx, project, photo_key):
        async with ctx.session() as session:
            await writer.drop(session, project, photo_key)
        await _ledger(ctx, project, photo_key, 'skipped', 'excluded')
        return {'skipped': 'a rule leaves this video out of created outputs'}
    async with ctx.session() as session:
        rows = await video_signal_reads.frames_of(session, project, photo_key)
        faces = await video_signal_reads.faces_by_frame(session, project, photo_key)
        tracks = await video_object_reads.tracks_of_video(session, project, photo_key)
        cues = await video_signal_reads.cues_of(session, project, photo_key)
        blur_limit = await culling_profile.blur_limit(session, project)
    if not rows:
        await _ledger(ctx, project, photo_key, 'failed', 'no_frames')
        return {'skipped': 'the video has no analyzed frame yet'}
    try:
        curve = await _loudness(ctx, store, dict(video), run_ffmpeg)
    except ffmpeg.InputRefusedError:
        curve = []
    except JobFailedError as failed:
        await _ledger(ctx, project, photo_key, 'failed', failed.code)
        raise
    except ffmpeg.FfmpegUnavailableError:
        await _ledger(ctx, project, photo_key, 'failed', 'encoder_unavailable')
        raise job_common.failure('encoder_unavailable') from None
    except OSError as exc:
        reason = 'out_of_space' if exc.errno == errno.ENOSPC else 'source_unreadable'
        await _ledger(ctx, project, photo_key, 'failed', reason)
        raise job_common.failure(reason) from None
    except STORE_ERRORS as exc:
        logger.warning('video_store_unavailable job_id=%s error=%s', ctx.job_id, type(exc).__name__)
        raise job_common.failure('store_unavailable') from None
    span = video_highlight.choose_span(
        build_frames(rows, faces, tracks),
        video['duration_s'] or rows[-1].t_s,
        curve,
        cues,
        blur_limit,
    )
    if span is None:
        return {'skipped': 'the video has no analyzed frame yet'}
    async with ctx.session() as session:
        await writer.save(
            session,
            project,
            photo_key,
            start_s=span.start_s,
            end_s=span.end_s,
            score=span.score,
            reasons=span.reasons,
            method=video_highlight.METHOD,
        )
    await _ledger(ctx, project, photo_key, 'done')
    return {
        'start_s': span.start_s,
        'end_s': span.end_s,
        'score': span.score,
        'reasons': list(span.reasons),
        'sound': bool(curve),
    }


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_highlight``: bind the project, build the store, run :func:`execute`."""
    from src.clients.storage.roots import build_rooted_store
    from src.config.storage import storage_root_paths

    async with bound_job_project(ctx) as project:
        return await execute(ctx, project=project, store=build_rooted_store(storage_root_paths()))
