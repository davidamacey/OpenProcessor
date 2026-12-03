"""The captions job: read the subtitle files beside a video, store each as a WebVTT track (chapter 14).

Per video the job finds its ``subtitle`` member files (a ``.srt`` or ``.vtt`` of the video's stem, linked by the
scan), normalises each with :mod:`src.domain.webvtt` (webvtt-py parses and writes; the bounds are 2 MB, 20,000 cues
and 20 tracks), writes the WebVTT under the video's folder of the store and its cues to ``video_caption_text``.
A file the bounds or the parser refuse is not a track: it is named in the job's result with its sentence. A track
whose source no longer holds it is removed with its file, so the tracks of a video always equal what is beside it.
The job reads nothing but the files it names; no ffmpeg runs for a sidecar.

The job is written to run again: every track is upserted on (video, source, language), so a repeat changes
nothing. It runs on the ``media_remux`` queue, where the worker mounts the store read-write.
"""

from __future__ import annotations

import asyncio
import errno
import functools
import logging
import posixpath
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import RootNotConfiguredError
from src.db.repos import library_photo_reads, library_video_reads as reads, video_captions as repo
from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.domain import video_words
from src.domain.job_failure import JobFailedError
from src.domain.webvtt import MAX_BYTES, MAX_TRACKS, CaptionRefusedError, Track, normalise
from src.services.jobs.bound import bound_job_project
from src.services.library.job_scratch import STORE_ERRORS, scratch_folder
from src.services.library.video import captions, ffmpeg, job_common


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

KIND: Final = 'library_video_captions'
SIDECAR: Final = 'sidecar'
EMBEDDED: Final = 'embedded'
ANALYSER_KIND: Final = 'video_captions'
CAPTIONS_VERSION: Final = '1'
"""The ``video_captions`` analyser: bump it when the way a track is made changes, so videos are captioned again."""
SUBTITLE_ROLE: Final = 'subtitle'
SCRATCH_KIND: Final = 'video-captions'
RUN_TIMEOUT_S: Final = 180
EXTRACT_BUDGET_S: Final = 7 * 60
"""All the extractions of one video together: under the kind's soft limit of 10 minutes, with room to store."""
NO_STREAM: Final = 'matches no streams'
"""What ffmpeg says of ``-map 0:s:<n>`` past the last subtitle stream (an error, so the loop knows it is done)."""
_ENDS_THE_JOB: Final = ('cancelled', 'timeout', 'out_of_space', 'encoder_unavailable')
"""Failures of a run that say nothing about the stream: the job stops, it does not try the next stream."""


@dataclass(frozen=True)
class Candidate:
    """A track found for the video and not yet stored."""

    source: str
    language: str | None
    track: Track


@dataclass
class Gathered:
    """What the sources gave: the tracks to keep, and each file that was refused with its reason."""

    tracks: list[Candidate] = field(default_factory=list)
    refused: list[dict[str, str]] = field(default_factory=list)
    embedded_read: bool = False
    """Whether the video's own subtitle streams were looked at: only then are its stored embedded tracks replaced."""

    def refuse(self, name: str, reason: str) -> None:
        self.refused.append(
            {'file': name, 'reason': reason, 'words': video_words.CAPTION_REFUSAL_WORDS[reason]}
        )

    def add(self, name: str, candidate: Candidate) -> None:
        """Keep a track unless its (source, language) is taken or the video already holds 20."""
        taken = {(c.source, c.language) for c in self.tracks}
        if (candidate.source, candidate.language) in taken:
            self.refuse(name, 'caption_duplicate')
        elif len(self.tracks) >= MAX_TRACKS:
            self.refuse(name, 'caption_too_many_tracks')
        else:
            self.tracks.append(candidate)


def _read_bounded(store: job_common.Store, key: str) -> bytes:
    """The bytes of a sidecar, at most one more than the bound (so an oversize file is told from one at the bound)."""
    path = store.local_path_for(key)
    with path.open('rb') as handle:
        return handle.read(MAX_BYTES + 1)


def gather_sidecars(store: job_common.Store, keys: Sequence[str], gathered: Gathered) -> None:
    """Read each subtitle file of ``keys`` (storage keys, any order) into ``gathered``; blocking."""
    for key in sorted(keys):
        name = posixpath.basename(key)
        try:
            data = _read_bounded(store, key)
        except (OSError, ValueError, RootNotConfiguredError):
            gathered.refuse(name, 'caption_unreadable')
            continue
        try:
            track = normalise(data, 'srt' if name.lower().endswith('.srt') else 'vtt')
        except CaptionRefusedError as refused:
            gathered.refuse(name, refused.reason)
            continue
        gathered.add(name, Candidate(SIDECAR, None, track))


def extract_argv(container: str | None, src: Path, vtt: Path, meta: Path, stream: int) -> list[str]:
    """One run that writes subtitle stream ``stream`` of ``src`` as WebVTT to ``vtt`` and its stream tags to ``meta``.

    The stream is mapped without ``?``: with it an index past the last stream would fall back to ffmpeg's
    default subtitle stream and write a copy of the first. Mapped plainly, a missing index is an error that
    says so (:data:`NO_STREAM`), which ends the loop of :func:`gather_embedded`.

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    pick = ['-map', f'0:s:{stream}']
    return [
        '-y',
        *ffmpeg.input_args(container, src),
        *pick,
        '-f',
        'webvtt',
        str(vtt),
        *pick,
        '-c',
        'copy',
        '-f',
        'ffmetadata',
        str(meta),
    ]


def stream_language(metadata: str) -> str | None:
    """The language the ``[STREAM]`` section of ffmpeg's metadata file gives, or ``None``."""
    in_stream = False
    for line in metadata.splitlines():
        if line.startswith('['):
            in_stream = line.strip() == '[STREAM]'
        elif in_stream and line.startswith('language='):
            return captions.language_of(line.partition('=')[2])
    return None


def _read_extracted(vtt: Path, meta: Path) -> tuple[str | None, bytes]:
    """The language and the bounded bytes of one extraction; blocking."""
    language = stream_language(meta.read_text(encoding='utf-8', errors='replace'))
    with vtt.open('rb') as handle:
        return language, handle.read(MAX_BYTES + 1)


async def gather_embedded(
    ctx: JobContext,
    store: job_common.Store,
    video: Mapping[str, Any],
    gathered: Gathered,
    run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run,
) -> None:
    """Extract the subtitle streams of the video's file, one ffmpeg run per stream, into ``gathered``.

    ffmpeg writes into the job's scratch folder; a stream it cannot turn into WebVTT (a bitmap or caption
    format) is refused by name and the next one is tried. A run that fails for a reason of its own (a
    timeout, a cancel, no room, no encoder) ends the job.

    Raises:
        JobFailedError: ``source_unreadable``, or the reason of a run that failed for itself.
    """
    deadline = time.monotonic() + EXTRACT_BUDGET_S
    async with (
        job_common.source_file(store, video['path'], video['source_state']) as src,
        scratch_folder(SCRATCH_KIND) as folder,
    ):
        for stream in range(MAX_TRACKS):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise job_common.failure('timeout')
            vtt, meta = folder / f'{stream}.vtt', folder / f'{stream}.meta'
            run = functools.partial(
                run_ffmpeg,
                extract_argv(video['container'], src, vtt, meta, stream),
                timeout_s=min(RUN_TIMEOUT_S, remaining),
                cancelled=ctx.cancelled,
            )
            result = await asyncio.to_thread(run)
            if result.ok:
                language, data = await asyncio.to_thread(_read_extracted, vtt, meta)
                name = f'subtitle stream {stream}'
                try:
                    track = normalise(data, 'vtt')
                except CaptionRefusedError as refused:
                    gathered.refuse(name, refused.reason)
                else:
                    gathered.add(name, Candidate(EMBEDDED, language, track))
            elif NO_STREAM in result.stderr_tail:
                return
            else:
                reason = ffmpeg.classify(
                    result.returncode, result.stderr_tail, result.timed_out, result.cancelled
                )
                if reason in _ENDS_THE_JOB:
                    logger.warning(
                        'video_captions_failed job_id=%s reason=%s stderr=%s',
                        ctx.job_id,
                        reason,
                        result.stderr_tail[-500:],
                    )
                    raise job_common.failure(reason)
                gathered.refuse(f'subtitle stream {stream}', 'caption_unreadable')


async def _store_tracks(
    ctx: JobContext,
    store: job_common.Store,
    *,
    project: uuid.UUID,
    project_key: int,
    image_id: uuid.UUID,
    photo_key: int,
    tracks: Sequence[Candidate],
    replaced: Sequence[str],
) -> int:
    """Write the files, then the rows and the ledger in one transaction; remove the files of tracks no source
    holds any more (only among the sources in ``replaced``: a source that was not read keeps its tracks). A row
    never points at a file that is not there: the files are written first."""
    keys = {
        (c.source, c.language): captions.vtt_key(
            project_key, image_id, captions.caption_wire_id(image_id, c.source, c.language)
        )
        for c in tracks
    }
    for c in tracks:
        await asyncio.to_thread(
            store.write_atomic, keys[(c.source, c.language)], c.track.vtt.encode()
        )
    async with ctx.session() as session:
        existing = {
            (r.source, r.language): r
            for r in await repo.tracks_of(session, project, photo_key, min_cues=0)
        }
        kept = [
            await repo.write_track(
                session,
                project,
                photo_key,
                existing=existing.get((c.source, c.language)),
                source=c.source,
                language=c.language,
                label=captions.track_label(c.source, c.language),
                vtt_key=keys[(c.source, c.language)],
                cues=c.track.cues,
            )
            for c in tracks
        ]
        stale = [
            r.caption_key
            for r in existing.values()
            if r.source in replaced and r.caption_key not in kept
        ]
        gone = await repo.drop_tracks(session, project, stale)
        analyser = await get_or_create_analyser(
            session, kind=ANALYSER_KIND, name=ANALYSER_KIND, version=CAPTIONS_VERSION, params={}
        )
        await record_ledger(
            session, project, [LedgerEntry(photo_key, ANALYSER_KIND, analyser, 'done')]
        )
    for key in gone:
        await asyncio.to_thread(store.delete_prefix, key)
    return len(kept)


async def _record_failure(ctx: JobContext, project: uuid.UUID, photo_key: int, reason: str) -> None:
    async with ctx.session() as session:
        analyser = await get_or_create_analyser(
            session, kind=ANALYSER_KIND, name=ANALYSER_KIND, version=CAPTIONS_VERSION, params={}
        )
        await record_ledger(
            session, project, [LedgerEntry(photo_key, ANALYSER_KIND, analyser, 'failed', reason)]
        )


async def _gather_embedded(
    ctx: JobContext,
    store: job_common.Store,
    video: Mapping[str, Any],
    gathered: Gathered,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
) -> None:
    """:func:`gather_embedded` when the file can have streams read, its failures as closed job reasons."""
    if video['container'] is None or video['source_state'] != 'present':
        return
    try:
        await gather_embedded(ctx, store, video, gathered, run_ffmpeg)
    except ffmpeg.FfmpegUnavailableError:
        raise job_common.failure('encoder_unavailable') from None
    except OSError as exc:
        reason = 'out_of_space' if exc.errno == errno.ENOSPC else 'source_unreadable'
        raise job_common.failure(reason) from None
    except STORE_ERRORS as exc:
        logger.warning('video_store_unavailable job_id=%s error=%s', ctx.job_id, type(exc).__name__)
        raise job_common.failure('store_unavailable') from None
    gathered.embedded_read = True


async def execute(
    ctx: JobContext,
    *,
    project: uuid.UUID,
    project_key: int,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run,
) -> dict[str, Any]:
    """Caption the video ``params['image_id']`` names; the answer is what was stored and what was refused.

    Nothing is stored when the video's own streams cannot be read for a reason of the job (the ledger row says
    ``failed`` with it); a stream that is not a caption is only named in the answer.
    """
    image_id = job_common.image_id_of(ctx)
    async with ctx.session() as session:
        video = await reads.video_by_image_id(session, project, image_id)
        subtitles = (
            []
            if video is None
            else await library_photo_reads.role_file_keys(
                session, project, video['photo_key'], SUBTITLE_ROLE
            )
        )
    if video is None:
        return {'skipped': 'the video is gone'}
    photo_key = video['photo_key']
    gathered = Gathered()
    await asyncio.to_thread(gather_sidecars, store, subtitles, gathered)
    try:
        await _gather_embedded(ctx, store, video, gathered, run_ffmpeg)
    except JobFailedError as failed:
        await _record_failure(ctx, project, photo_key, failed.code)
        raise
    stored = await _store_tracks(
        ctx,
        store,
        project=project,
        project_key=project_key,
        image_id=image_id,
        photo_key=photo_key,
        tracks=gathered.tracks,
        replaced=(SIDECAR, EMBEDDED) if gathered.embedded_read else (SIDECAR,),
    )
    for refusal in gathered.refused:
        logger.info(
            'video_caption_refused job_id=%s file=%s reason=%s',
            ctx.job_id,
            refusal['file'],
            refusal['reason'],
        )
    return {'tracks': stored, 'refused': gathered.refused}


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_captions``: bind the project, build the store, run :func:`execute`."""
    from src.clients.storage.roots import build_rooted_store
    from src.config.project_context import current_project_key
    from src.config.storage import storage_root_paths

    async with bound_job_project(ctx) as project:
        return await execute(
            ctx,
            project=project,
            project_key=current_project_key(),
            store=build_rooted_store(storage_root_paths()),
        )
