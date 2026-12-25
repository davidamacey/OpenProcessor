"""Run the image-unit scopes (``detect``, ``pose``, ``obb``, ``open_vocab``, ``embed``, ``faces``, ``ocr``, ``signals``) over a list of images.

Shared by the in-request path and the queued job, so both execute the
same code on the same inputs: the stored photos and the items on them are read
fresh per chunk, so a job that runs long after the request that planned it
works from current state, not from anything the API process held.
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.queries.rerun_locks import count_locked_on_photos
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.staged_analysis import ANALYSIS_SCOPES
from src.services.curation.reprocess_analysis import analyse_chunk, refuse_off_scopes
from src.services.curation.reprocess_box_models import box_model_chunk
from src.services.curation.reprocess_classify import classify_chunk
from src.services.curation.reprocess_detect import redetect_image
from src.services.curation.reprocess_embed import ALL_PARTS, new_image_gate, reembed_items
from src.services.curation.reprocess_embed_spec import EmbedSpec, embed_targets
from src.services.curation.reprocess_gpu_embed import gpu_embed_route
from src.services.curation.reprocess_models import ReprocessScope, ReprocessScopeResult
from src.services.curation.reprocess_open_vocab import OpenVocabPass, active_set_for_run
from src.services.curation.reprocess_targets import photos_for_image_ids
from src.services.curation.training_protection import protected_by_models, protection_sentence
from src.services.detection.segmenter_http import segment_image_prompts_http


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Coroutine

    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.open_vocab_run import SegmentImage
    from src.services.curation.reprocess_embed import EmbedTarget
    from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute

logger = get_logger(__name__)

CHUNK = 64
EMBED_CHUNKS_IN_FLIGHT = 2
"""Chunks of a pure ``embed`` pass embedded at once: the next chunk starts on its images while the
last ones of this chunk finish and its vectors are written, so no chunk boundary idles the encoder
(#259). They share one in-flight bound of images, so memory does not grow with the window."""
IMAGE_SCOPES: tuple[ReprocessScope, ...] = (
    'detect', 'pose', 'obb', 'classify', 'open_vocab', 'embed', 'faces', 'expressions', 'ocr', 'signals', 'focus',
)  # fmt: skip


def _failed_images(results: dict[ReprocessScope, ReprocessScopeResult]) -> int:
    return max(r.failed + r.not_found for r in results.values())


@dataclass
class ChunkRead:
    """What one chunk needs before it is processed: its stored photos and, for the ``embed`` scope,
    the targets read from them. A failed targets read is kept, not raised, so it fails only its
    own chunk when that chunk is reached."""

    photos: list[StoredPhoto]
    targets: list[EmbedTarget] | BaseException | None = None


async def read_chunk(chunk: list[str], embed: EmbedSpec | None) -> ChunkRead:
    photos = await photos_for_image_ids(chunk)
    if embed is None or not photos:
        return ChunkRead(photos)
    (targets,) = await asyncio.gather(embed_targets(photos, embed), return_exceptions=True)
    return ChunkRead(photos, targets)


async def read_chunks(
    image_ids: list[str], embed: EmbedSpec | None
) -> AsyncGenerator[tuple[list[str], ChunkRead]]:
    """``(chunk ids, their read)`` in order, reading chunk N+1 while the caller handles chunk N,
    so the pass does not wait on a read between chunks (#259). Closing it cancels the read ahead."""

    def start(at: int) -> asyncio.Task[ChunkRead]:
        return asyncio.create_task(read_chunk(image_ids[at : at + CHUNK], embed))

    ahead = start(0) if image_ids else None
    try:
        for at in range(0, len(image_ids), CHUNK):
            assert ahead is not None
            read = await ahead
            ahead = start(at + CHUNK) if at + CHUNK < len(image_ids) else None
            yield image_ids[at : at + CHUNK], read
    finally:
        if ahead is not None:
            ahead.cancel()
            await asyncio.gather(ahead, return_exceptions=True)


async def embed_image_chunk(
    gpu: GpuEmbedRoute,
    photos: list[StoredPhoto],
    spec: EmbedSpec,
    res: ReprocessScopeResult,
    targets: list[EmbedTarget] | BaseException | None = None,
    gate: asyncio.Semaphore | None = None,
) -> None:
    """The ``embed`` scope over one chunk of stored photos, accumulating into ``res``. ``targets`` is the
    chunk's already-read targets (:func:`read_chunk`); read here when absent.
    ``gpu`` is the frame-engine route every photo goes to; ``gate`` is the pass's shared in-flight bound
    of images. An encoder failure counts
    every image of the chunk as failed; a refusal of the project's space (``EmbeddingSpaceError``:
    another encoder or size) is not a failure of the images, it ends the job with its text."""
    try:
        if isinstance(targets, BaseException):
            raise targets
        counts = await reembed_items(
            gpu,
            targets if targets is not None else await embed_targets(photos, spec),
            parts=spec.part_set,
            only_missing=spec.only_missing,
            gate=gate,
        )
    except (EmbeddingSpaceError, EngineUnavailableError):
        raise
    except Exception as exc:
        logger.warning('reprocess_embed_failed', error=str(exc), exc_info=True)
        res.failed += len(photos)
        return
    res.queued += counts['images']
    res.failed += counts['missing_image']
    for key in ('items', 'crop_written', 'frame_written', 'region_written'):
        res.add_count(key, counts[key])


async def _detect_chunk(
    service: CurationIngestService,
    photos: list[StoredPhoto],
    res: ReprocessScopeResult,
    models: set[str],
) -> None:
    """Re-detect a chunk of stored photos. The chunk's protection read comes first and outside the
    per-photo ``try``: a database error fails the job, it is never "not protected" (a photo a trained
    model saw is not sent to the engine, gets no detection, and is counted ``protected_skipped``).
    The same read gives ``locked_skipped``: the items a person decided, which the run leaves as
    they are (their claims find their subject again)."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        protected = await protected_by_models(session, project, [p.image_id for p in photos])
        open_photos = [p for p in photos if p.image_id not in protected]
        res.locked_skipped += await count_locked_on_photos(
            session, [p.photo_key for p in open_photos]
        )
    if protected:
        res.add_count('protected_skipped', len(protected))
        models.update(protected.values())
        res.detail['protected_sentence'] = protection_sentence(sorted(models))
    for photo in open_photos:
        try:
            counts = await redetect_image(service, photo)
        except EngineUnavailableError:
            raise
        except Exception as exc:
            logger.warning(
                'reprocess_detect_failed', image_id=photo.image_id, error=str(exc), exc_info=True
            )
            res.failed += 1
            continue
        res.queued += 1
        for key in ('refreshed', 'created', 'removed'):
            res.add_count(key, counts[key])


class _ChunkWindow:
    """The chunks being embedded at once and the images done so far, counted in chunk order."""

    def __init__(
        self,
        size: int,
        results: dict[ReprocessScope, ReprocessScopeResult],
        on_progress: Callable[[int, int], None] | None,
    ) -> None:
        self.size = size
        self.done = 0
        self._results = results
        self._on_progress = on_progress
        self._running: deque[tuple[asyncio.Task[None], int]] = deque()

    def start(self, chunk_size: int, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self._running.append((task, chunk_size))
        return task

    def count(self, size: int) -> None:
        self.done += size
        if self._on_progress is not None:
            self._on_progress(self.done, _failed_images(self._results))

    async def settle(self, keep: int) -> None:
        """Wait for the oldest chunks until at most ``keep`` run."""
        while len(self._running) > keep:
            task, size = self._running.popleft()
            await task
            self.count(size)

    async def abandon(self) -> None:
        """Cancel what still runs (the job ended abnormally) and wait for it to stop."""
        tasks = [task for task, _ in self._running]
        self._running.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _analysis_chunks(
    service: CurationIngestService,
    scopes: list[ReprocessScope],
    photos: list[StoredPhoto],
    results: dict[ReprocessScope, ReprocessScopeResult],
) -> None:
    """The analysis scopes among ``scopes`` over one chunk's photos, in :data:`ANALYSIS_SCOPES` order."""
    for analysis in ANALYSIS_SCOPES:
        if analysis not in scopes:
            continue
        if analysis in ('pose', 'obb'):
            await box_model_chunk(service, analysis, photos, results[analysis])
        elif analysis == 'classify':
            await classify_chunk(service, photos, results['classify'])
        else:
            await analyse_chunk(service, analysis, photos, results[analysis])


async def process_images(
    service: CurationIngestService,
    *,
    scopes: list[ReprocessScope],
    image_ids: list[str],
    should_cancel: Callable[[], bool] = lambda: False,
    on_progress: Callable[[int, int], None] | None = None,
    embed: EmbedSpec | None = None,
    segment: SegmentImage | None = None,
) -> tuple[list[ReprocessScopeResult], bool]:
    """Run ``scopes`` (a subset of :data:`IMAGE_SCOPES`) over ``image_ids``.

    ``embed`` says which items and parts the ``embed`` scope covers (default:
    every item on the images, every part, rewritten).

    Returns ``(per-scope results, cancelled)``. An image that does not exist
    counts ``not_found``; one the engine cannot read or that raises counts
    ``failed`` for that scope; the rest continue.

    Raises:
        EngineUnavailableError: the engine cannot take photos now (down, or the models are
            still loading). That is not a fact about the images, so none is counted failed: the
            caller refuses (503) or waits and runs the pass again.
    """
    await refuse_off_scopes(scopes)
    embed_spec = embed or EmbedSpec(parts=sorted(ALL_PARTS))
    results = {s: ReprocessScopeResult(scope=s, selected=len(image_ids)) for s in scopes}
    ov_pass: OpenVocabPass | None = None
    if 'open_vocab' in scopes:
        ov, revision = await active_set_for_run()
        ov_pass = await OpenVocabPass.start(
            ov, revision, segment or segment_image_prompts_http, results['open_vocab']
        )
    cancelled = False
    protected_models: set[str] = set()
    # Targets are read ahead only when nothing else runs first on a chunk: detect and open-vocab
    # change the items, and the embed must see them as they are after. The same rule lets chunks
    # overlap: only then is a chunk's embed independent of the one before it.
    pure_embed = set(scopes) == {'embed'}
    chunk_embed = embed_spec if pure_embed else None
    window = _ChunkWindow(EMBED_CHUNKS_IN_FLIGHT if pure_embed else 1, results, on_progress)
    gpu = await gpu_embed_route(service) if 'embed' in scopes else None
    gate = new_image_gate() if 'embed' in scopes else None
    try:
        async with aclosing(read_chunks(image_ids, chunk_embed)) as chunks:
            async for chunk, read in chunks:
                if should_cancel():
                    cancelled = True
                    break
                photos = read.photos
                found = {p.image_id for p in photos}
                missing = [i for i in chunk if i not in found]
                for scope in scopes:
                    results[scope].not_found += len(missing)
                if 'detect' in scopes:
                    await _detect_chunk(service, photos, results['detect'], protected_models)
                if ov_pass is not None:
                    finished = 0

                    def _image_done(base: int = window.done) -> None:
                        nonlocal finished
                        finished += 1
                        if on_progress is not None:
                            on_progress(base + finished, _failed_images(results))

                    cancelled |= await ov_pass.run_images(
                        service, photos, should_cancel=should_cancel, on_image=_image_done
                    )
                await _analysis_chunks(service, scopes, photos, results)
                if gpu is not None and photos:
                    embedding = embed_image_chunk(
                        gpu,
                        photos,
                        embed_spec,
                        results['embed'],
                        read.targets,
                        gate,
                    )
                    window.start(len(chunk), embedding)
                    await window.settle(window.size - 1)
                else:
                    await window.settle(0)
                    window.count(len(chunk))
        await window.settle(0)
    except BaseException:
        await window.abandon()
        raise
    if ov_pass is not None:
        await ov_pass.finish()
    return [results[s] for s in scopes], cancelled


__all__ = ['CHUNK', 'IMAGE_SCOPES', 'embed_image_chunk', 'process_images']
