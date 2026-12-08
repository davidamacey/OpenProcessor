"""The body of job kind ``library_render``: one slideshow of a memory, as an MP4 file.

The render row holds the timeline and preset frozen when the person asked. The job:

1. drops every shot whose photo is no longer eligible (``timelines.eligible_photo_keys``, the rule a
   created output obeys) and writes the member rows and ``n_photos`` of what stays;
2. asks the engine for each still shot's picture file (``crops.py``) and draws the cards and captions
   (``overlays.py``); Python opens no photo. A clip shot has no picture file: its video is read in place (or
   fetched into the render's scratch folder when the store is a bucket) and FFmpeg seeks to its span;
3. builds the filtergraph (``ffmpeg_graph.py``) and runs FFmpeg through ``video.ffmpeg.run`` (a
   hardened child with a timeout, progress and cancel): NVENC when this process's self-test proved it
   and libx264 otherwise, and libx264 again when a NVENC run fails for a reason the CPU may not share; a
   clip is decoded on NVDEC when the self-test proved it and the stream is one the card takes
   (``video.gpu_media``);
4. writes the file atomically (``<id>.part.mp4`` then a rename) to ``projects/<slug>/library/renders/``
   and marks the row ``done``.

Any end that is not ``done`` marks the row ``failed`` and removes the part file, so no bytes outlive a
failed row. The encoder and decoder that ran, and the reason of each CPU fallback, are in
``jobs.progress.counters`` (``encoder``, ``decoder``, ``encoder_fallback``, ``decoder_fallback``); the render route
serves the encoder.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import tempfile
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path_keys import in_bucket
from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.job_kinds.library_render import RENDER_SOFT_LIMIT_S
from src.config.storage import storage_root_paths, store_is_bucket
from src.core.logging import get_logger
from src.db.repos import library_video_reads as video_reads, music_tracks, renders
from src.db.repos.photos import PhotoRow, load_photos, photo_keys_by_image_id
from src.db.session import async_session_factory
from src.domain.content_ref import ContentRef
from src.domain.job_failure import JobFailedError
from src.domain.memory_timeline import Timeline, drop_shots
from src.domain.storage_keys import make_key
from src.services.curation.derived_files import DerivedBusyError, DerivedPhoto, DerivedRenderError
from src.services.jobs.bound import bound_job_project
from src.services.library.job_scratch import STORE_ERRORS, scratch_folder
from src.services.library.memories.eligibility import EligibilityError, eligibility
from src.services.library.render import assemble
from src.services.library.render.crops import CropFetch, ShotWant, shot_box, shot_files
from src.services.library.render.ffmpeg_graph import BuiltGraph, build_graph, ffmpeg_arguments
from src.services.library.timelines import eligible_photo_keys
from src.services.library.video import encoder_check, ffmpeg, gpu_media
from src.services.library.video.job_common import source_file


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.hardened_child import RunResult
    from src.clients.storage.roots import RootedStore
    from src.domain.video_codec import VideoFacts
    from src.services.library.memories.eligibility import Eligibility
    from src.services.library.video.gpu_media import Encoder
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

LIMIT_MARGIN_S: Final = 120
LOGGED_STDERR_CHARS: Final = 4000
CPU_CANNOT_CURE: Final = frozenset({'cancelled', 'timeout', 'out_of_space', 'source_unreadable'})
"""Failures a second run on the CPU would meet again; any other failure of a hardware run is tried on the
CPU, whose own failure is then the one stored (NVENC's open failure carries no word that names it: the live
text was ``Could not open encoder before EOF`` and ``-22 (Invalid argument)``)."""
PROGRESS_EVERY_S: Final = 2.0
PROGRESS_WRITE_WAIT_S: Final = 5.0
SENTENCES: Final = {
    'no_photos': 'no photo of this slideshow is left that the library may show',
    'rules_unreadable': "the library's culling profile cannot be read, so no photo is known to be allowed",
    'photo_unreadable': 'a photo of this slideshow could not be read',
    'engine_busy': 'the photo engine was too busy to cut the pictures; try again',
    'music_missing': 'the music track of this slideshow was deleted',
    'source_unreadable': 'a file the render needs could not be read',
    'unsupported_input': 'a picture the render needs is not one FFmpeg can read',
    'filter_failed': 'the render could not put its pictures, clips and transitions together; try again, '
    'and report it if it fails again',
    'out_of_space': 'there is no space left to write the render',
    'timeout': 'rendering took too long',
    'encoder_unavailable': 'the render service has no working video encoder',
    'cancelled': 'the render was canceled',
    'store_unavailable': 'the file store could not be reached to read the pictures of this slideshow',
}


def _failure(reason: str) -> JobFailedError:
    return JobFailedError(reason, SENTENCES[reason])


@functools.cache
def _proven() -> dict[str, bool | str]:
    """This worker process's own self-test (one real NVENC encode and one NVDEC decode), run once per process: a
    card does not appear or go away while a worker lives."""
    return encoder_check.self_test()


def process_encoder() -> Encoder:
    """The encoder this worker process uses: ``hardware`` when its self-test proved NVENC, else ``cpu``."""
    return 'hardware' if _proven()['nvenc'] is True else 'cpu'


def process_nvdec() -> bool:
    """Whether this worker process proved NVDEC (the decode of a clip of a memory)."""
    return _proven()['nvdec'] is True


def output_keys(project_slug: str, render_id: uuid.UUID) -> tuple[str, str]:
    """``(part key, final key)`` of a render's file under ``projects/<slug>/library/renders/``."""
    folder = ('projects', project_slug, 'library', 'renders')
    return (
        make_key(*folder, f'{render_id}.part.mp4'),
        make_key(*folder, f'{render_id}.mp4'),
    )


def derived_of_row(row: PhotoRow, store: RootedStore) -> DerivedPhoto:
    """A photo row as the engine's derived-file calls take it: the path of a local original, the key of a
    bucket one, and its content reference when the hash is known."""
    content = (
        None
        if row.content_sha256 is None
        else ContentRef(row.size_bytes, row.imohash.hex(), row.content_sha256.hex())
    )
    # an original in a bucket has no path: the engine call takes its key
    path = (
        row.storage_key
        if in_bucket(row.storage_key)
        else str(store.local_path_for(row.storage_key))
    )
    return DerivedPhoto(row.image_id, path, storage_key=row.storage_key, content=content)


@asynccontextmanager
async def _crop_scratch(store: RootedStore) -> AsyncIterator[CropFetch | None]:
    """With a bucket store, the scratch folder the crop files are fetched into (removed on exit)."""
    if not store_is_bucket():
        yield None
        return
    async with scratch_folder('render') as folder:
        yield CropFetch(store, folder)


async def _kept(
    session: AsyncSession,
    project: uuid.UUID,
    e: Eligibility,
    timeline: Timeline,
    memory_key: int,
) -> tuple[Timeline, list[PhotoRow]]:
    """The timeline without the shots whose photo is gone or no longer eligible, and the photo of
    each remaining shot."""
    ids = [shot.image_id for shot in timeline.items]
    if any(s.clip is not None and s.clip.image_id != s.image_id for s in timeline.items):
        raise _failure('photo_unreadable')
    keys = await photo_keys_by_image_id(session, project, ids)
    eligible = await eligible_photo_keys(session, project, e, list(keys.values()), memory_key)
    keep = [keys.get(image_id) in eligible for image_id in ids]
    if not any(keep):
        raise _failure('no_photos')
    if not all(keep):
        timeline = drop_shots(timeline, keep)
    rows = {r.photo_key: r for r in await load_photos(session, project, keys.values())}
    photos = [rows.get(keys[shot.image_id]) for shot in timeline.items]
    if any(photo is None for photo in photos):
        raise _failure('photo_unreadable')
    return timeline, [photo for photo in photos if photo is not None]


async def _track_path(
    session: AsyncSession, project: uuid.UUID, timeline: Timeline, store: RootedStore
) -> Path | None:
    if timeline.music is None:
        return None
    track = await music_tracks.file_of(session, project, uuid.UUID(timeline.music.track_id))
    if track is None:
        raise _failure('music_missing')
    return store.local_path_for(track.storage_key)


class _Progress:
    """Throttled progress writes, called from the thread that reads FFmpeg's output."""

    def __init__(
        self, ctx: JobContext, loop: asyncio.AbstractEventLoop, total_s: float, encoder: Encoder
    ) -> None:
        self._ctx = ctx
        self._loop = loop
        self._total_s = max(total_s, 0.001)
        self._encoder = encoder
        self._last = time.monotonic()

    def __call__(self, seconds: float) -> None:
        now = time.monotonic()
        if now - self._last < PROGRESS_EVERY_S:
            return
        self._last = now
        percent = min(99, int(100 * seconds / self._total_s))
        written = asyncio.run_coroutine_threadsafe(
            self._ctx.progress(percent, 100, 'encoding', counters={'encoder': self._encoder}),
            self._loop,
        )
        try:
            written.result(timeout=PROGRESS_WRITE_WAIT_S)
        except concurrent.futures.TimeoutError:  # progress is advisory: skip this write
            written.cancel()


def _reason(result: RunResult) -> str:
    """The reason of a failed run: ffmpeg's own classification, except that a failure of the filter graph is
    ours (the graph is built here), not the input's."""
    reason = ffmpeg.classify(
        result.returncode, result.stderr_tail, result.timed_out, result.cancelled
    )
    if reason == 'unsupported_input' and ffmpeg.failed_in_filter_graph(result.stderr_tail):
        return 'filter_failed'
    return reason


async def _encode(
    ctx: JobContext, graph: BuiltGraph, graph_file: Path, output: Path, encoder: Encoder
) -> Encoder:
    """Run FFmpeg; a hardware run that fails for a reason other than :data:`CPU_CANNOT_CURE` is retried
    once on the CPU. The encoder that ran."""
    attempts: list[Encoder] = [encoder] if encoder == 'cpu' else [encoder, 'cpu']
    started = time.monotonic()
    loop = asyncio.get_running_loop()
    reason = 'encoder_unavailable'
    for kind in attempts:
        arguments = ffmpeg_arguments(
            graph, graph_file=str(graph_file), output=str(output), encoder=kind
        )
        result = await asyncio.to_thread(
            ffmpeg.run,
            arguments,
            timeout_s=max(1.0, RENDER_SOFT_LIMIT_S - LIMIT_MARGIN_S - (time.monotonic() - started)),
            on_progress=_Progress(ctx, loop, graph.total_s, kind),
            cancelled=ctx.cancelled,
        )
        if result.ok:
            return kind
        logger.warning(
            'render_encode_failed',
            job_id=str(ctx.job_id),
            encoder=kind,
            returncode=result.returncode,
            stderr=result.stderr_tail[-LOGGED_STDERR_CHARS:],
        )
        reason = _reason(result)
        if reason in CPU_CANNOT_CURE:
            break
    raise _failure(reason)


async def _draw_and_encode(
    ctx: JobContext,
    store: RootedStore,
    timeline: Timeline,
    photos: list[PhotoRow],
    files: list[Path],
    music_path: Path | None,
    part_key: str,
    encoder: Encoder,
    decodes: list[gpu_media.Decode | None],
) -> tuple[Path, BuiltGraph, Encoder]:
    """Draw the cards, build the filtergraph and encode into the part file: ``(part file, graph, encoder)``."""
    with tempfile.TemporaryDirectory(prefix='op-render-') as folder:
        work = Path(folder)
        pictures = await asyncio.to_thread(assemble.draw_pictures, work, timeline)
        graph = build_graph(
            preset=timeline.preset,
            fps=timeline.fps,
            shots=assemble.shot_inputs(
                timeline,
                files,
                pictures.captions,
                [p.width / p.height for p in photos],
                decodes,
            ),
            title_card=pictures.title,
            end_card=pictures.end,
            music=None
            if timeline.music is None or music_path is None
            else assemble.music_input(timeline.music, music_path),
        )
        graph_file = work / 'graph.txt'
        await asyncio.to_thread(graph_file.write_text, graph.filter_complex, 'utf-8')
        output = store.reserve_path(part_key)
        used = await _encode(ctx, graph, graph_file, output, encoder)
    return output, graph, used


def _clip_decodes(
    timeline: Timeline,
    photos: list[PhotoRow],
    facts: dict[int, VideoFacts],
    nvdec: bool,
) -> list[gpu_media.Decode | None]:
    """How each shot's video is decoded (``None`` for a still): NVDEC for a stream the card takes, the frames copied
    back for the render's CPU filter graph; a clip with no stored facts is a recorded software decode."""
    return [
        None
        if shot.clip is None
        else gpu_media.plan_decode(facts[photo.photo_key], nvdec, frames='system')
        if photo.photo_key in facts
        else gpu_media.Decode('cpu', 'codec_not_decodable', ())
        for shot, photo in zip(timeline.items, photos, strict=True)
    ]


async def _render(
    ctx: JobContext, row: renders.RenderToDo, render_id: uuid.UUID, store: RootedStore
) -> dict[str, Any]:
    project, slug = ctx.project_id, ctx.project_slug
    if project is None or slug is None:
        raise ValueError('a render belongs to a project')
    encoder = await asyncio.to_thread(process_encoder)
    await ctx.progress(0, 100, 'preparing', counters={'encoder': encoder}, force=True)
    try:
        async with async_session_factory()() as session:
            e = await eligibility(session, project)
    except EligibilityError:
        raise _failure('rules_unreadable') from None
    async with ctx.session() as session:
        if not await renders.mark_running(session, row.render_key):
            return {'skipped': 'the render ended or was deleted'}
        timeline, photos = await _kept(
            session, project, e, Timeline.from_document(row.timeline), row.memory_entity_key
        )
        facts = await video_reads.facts_by_photo_keys(
            session,
            project,
            [p.photo_key for shot, p in zip(timeline.items, photos, strict=True) if shot.clip],
        )
        await renders.replace_members(
            session, project, row.render_key, [p.photo_key for p in photos]
        )
        music_path = await _track_path(session, project, timeline, store)
    wants = [
        ShotWant(
            derived_of_row(photo, store),
            shot_box(
                shot.motion.from_, shot.motion.to, photo.width / photo.height, timeline.preset
            ),
        )
        for shot, photo in zip(timeline.items, photos, strict=True)
        if shot.clip is None
    ]
    part_key, final_key = output_keys(slug, render_id)
    async with _crop_scratch(store) as fetch, AsyncExitStack() as videos:
        try:
            stills = iter(await shot_files(wants, timeline.preset, fetch))
            files = [
                await videos.enter_async_context(
                    source_file(store, photo.storage_key, photo.source_state)
                )
                if shot.clip is not None
                else next(stills)
                for shot, photo in zip(timeline.items, photos, strict=True)
            ]
        except DerivedBusyError:
            raise _failure('engine_busy') from None
        except (DerivedRenderError, FileNotFoundError):
            raise _failure('photo_unreadable') from None
        except STORE_ERRORS:
            raise _failure('store_unavailable') from None
        # FFmpeg reads the fetched copies until the encode ends
        decodes = _clip_decodes(timeline, photos, facts, await asyncio.to_thread(process_nvdec))
        output, graph, used = await _draw_and_encode(
            ctx, store, timeline, photos, files, music_path, part_key, encoder, decodes
        )
    size = output.stat().st_size
    store.commit(part_key, final_key)
    async with ctx.session() as session:
        stored = await renders.mark_done(
            session, row.render_key, output_key=final_key, duration_s=graph.total_s, size_bytes=size
        )
    if not stored:
        await asyncio.to_thread(store.delete_prefix, final_key)
        return {'skipped': 'the render was deleted while it ran'}
    media = gpu_media.record(
        'render', encoder=gpu_media.encoder_used(encoder, used), decode=gpu_media.summarise(decodes)
    )
    await ctx.progress(100, 100, 'done', counters=media, force=True)
    return {'duration_s': graph.total_s, 'bytes': size, 'shots': len(timeline.items), **media}


async def _undo(
    ctx: JobContext, row: renders.RenderToDo, store: RootedStore, keys: tuple[str, str]
) -> None:
    """The render did not finish: its row is ``failed`` and no file of it stays."""
    for key in keys:
        try:
            await asyncio.to_thread(store.delete_prefix, key)
        except (RootNotConfiguredError, ValueError, OSError):
            logger.warning('render_file_not_removed', job_id=str(ctx.job_id), key=key)
    async with ctx.session() as session:
        await renders.mark_failed(session, row.render_key)


async def run(ctx: JobContext) -> dict[str, Any]:
    """Render the render named by ``params['render_id']`` in the job's project."""
    if ctx.project_id is None or ctx.project_slug is None:
        raise ValueError('a render belongs to a project')
    render_id = uuid.UUID(str(ctx.params['render_id']))
    async with bound_job_project(ctx):
        return await _run_bound(ctx, ctx.project_id, ctx.project_slug, render_id)


async def _run_bound(
    ctx: JobContext, project: uuid.UUID, slug: str, render_id: uuid.UUID
) -> dict[str, Any]:
    """The render with the project bound: the eligibility rules and the derived-file keys read it."""
    async with ctx.session() as session:
        row = await renders.load(session, project, render_id)
    if row is None:
        return {'skipped': 'the render was deleted'}
    if row.status not in ('queued', 'running'):
        return {'skipped': f'the render is {row.status}'}
    store = build_rooted_store(storage_root_paths())
    finished = False
    try:
        result = await _render(ctx, row, render_id, store)
        finished = True
        return result
    finally:
        if not finished:
            await _undo(ctx, row, store, output_keys(slug, render_id))
