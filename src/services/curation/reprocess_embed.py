"""The ``embed`` scope: recompute derived vectors.

Embeddings are derived data, not labels, so locked items are included. Per
item: the PE crop embedding (``pe_embedding``) and one region embedding per
embeddable box (accepted and false-positive; ``region_box_embeddings``,
written through ``write_box_embeddings`` so the box list is never touched);
per image: the whole-frame PE embedding on the images doc. Written: the
vectors, ``embedding_state`` and, for an item that had neither a class nor a
cluster (stored without a vector), the cluster placement ingest would have
given it. Class fields are never written.

``reembed_items`` is the one function behind the ``embed`` reprocess scope
and ``scripts/curation/backfill_region_embeddings.py``. Given a GPU route
(:mod:`~src.services.curation.reprocess_gpu_embed`), a photo at or above the
ingest size gate is decoded and its stored boxes embedded on the GPU; every
other photo, and any the GPU decode declines, is decoded here.
"""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageOps

from src.clients import photo_path
from src.clients.occ import occ_skip_on_conflict_bulk
from src.clients.storage.roots import RootNotConfiguredError
from src.config import get_curation_config
from src.core.logging import get_logger
from src.domain.content_ref import PhotoFile
from src.domain.embedding_spaces import Target
from src.domain.embedding_state import EMBEDDED
from src.domain.region_boxes import read_boxes
from src.services.curation.image_serving import is_servable_image_path
from src.services.curation.ingest_index import crop_pil, place_vectors
from src.services.curation.item_doc import placement_fields
from src.services.curation.region_box_edits import same_box
from src.services.curation.region_box_embeddings import (
    embeddable,
    entry_for,
    missing_boxes,
    write_box_embeddings,
)
from src.services.curation.reprocess_gpu_embed import embed_on_gpu
from src.services.embedding_spaces.encoder_guard import require_encoder_for
from src.services.embedding_spaces.readers import (
    WriteFields,
    frame_vector_field,
    item_write_fields,
    vector_source_excludes,
)
from src.services.near_duplicates import pending as near_dup_pending
from src.utils.cpu_pool import offload_always, run_cpu
from src.utils.vectors import float_list


if TYPE_CHECKING:
    from collections.abc import Sequence

    from opensearchpy import AsyncOpenSearch

    from src.clients.pe_encoder import PEEncoder
    from src.domain.region_boxes import RegionBox
    from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute

logger = get_logger(__name__)

ALL_PARTS = frozenset({'crop', 'frame', 'region'})
_BATCH = 32
_IMAGES_IN_FLIGHT = 16
"""Images embedded at once: enough crops in flight to fill an engine batch, few enough that
their decoded pixels stay small."""


def new_image_gate() -> asyncio.Semaphore:
    """The in-flight bound of a pass. A pass that embeds several chunks at once shares one."""
    return asyncio.Semaphore(_IMAGES_IN_FLIGHT)


@dataclass
class EmbedTarget:
    """One image and the items on it to re-embed."""

    image_id: str
    image_path: str
    items: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    """``(crop_id, _source)``; the source needs ``bbox_norm`` for the crop
    part, the region boxes (and, for ``only_missing``, the stored box
    embeddings' ids and geometry) for the region part, and ``cluster_partition_id``
    for the cluster placement of an item that was never placed."""
    skip_crop: frozenset[str] = frozenset()
    """Crop ids that already have a vector and keep it (``only_missing``)."""


def target_has_work(target: EmbedTarget, parts: frozenset[str], *, only_missing: bool) -> bool:
    """Whether embedding ``target`` writes anything: the one test behind the
    applied run's ``images`` count and the dry run's ``images_to_embed``."""
    if 'frame' in parts:
        return True
    if 'crop' in parts and any(
        s.get('bbox_norm') and cid not in target.skip_crop for cid, s in target.items
    ):
        return True
    return 'region' in parts and any(
        (missing_boxes(s) if only_missing else embeddable(read_boxes(s))) for _, s in target.items
    )


def _read_image(path: str) -> bytes | None:
    """The encoded file at ``path`` if it is a servable path, else ``None``
    (fail closed: an unservable stored path is never read)."""
    if not is_servable_image_path(path):
        return None
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        logger.warning('reembed_image_unreadable', path=path, error=str(exc))
        return None


async def _photo_file(path: str) -> PhotoFile | None:
    """The stored photo as the Rust front describes it (key, size, hashes), for the engine to read
    by its key; ``None`` when the path is unservable or its file is gone (the photo is reported as
    missing, as an unreadable file always was)."""
    try:
        key = await asyncio.to_thread(photo_path.file_key, path)
    except (photo_path.UnservablePathError, RootNotConfiguredError) as exc:
        logger.warning('reembed_image_unreadable', path=path, error=str(exc))
        return None
    [answer] = await photo_path.get_photo_path_client().fingerprint([key])
    if isinstance(answer, photo_path.PhotoPathError):
        logger.warning(
            'reembed_image_unreadable', path=path, error=f'{answer.kind}: {answer.detail}'
        )
        return None
    return PhotoFile(key, answer)


def _decode_image(data: bytes, path: str) -> Image.Image | None:
    """The EXIF-transposed RGB image encoded in ``data``, ``None`` when undecodable."""
    try:
        with Image.open(io.BytesIO(data)) as raw:
            raw.load()
            img = ImageOps.exif_transpose(raw)
            return img if img.mode == 'RGB' else img.convert('RGB')
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        logger.warning('reembed_image_unreadable', path=path, error=str(exc))
        return None


def _pixel_box(
    bbox_norm: Sequence[float], width: int, height: int
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox_norm)
    return (x1 * width, y1 * height, x2 * width, y2 * height)


def crop_arrays(img: Image.Image, boxes: Sequence[Sequence[float]]) -> list[np.ndarray]:
    """The decoded pixels of each stored ``bbox_norm`` box of ``img`` (never re-encoded: a
    JPEG round trip moves the vector of a small box of a large photo, #360)."""
    return [np.asarray(crop_pil(img, _pixel_box(box, *img.size))) for box in boxes]


@dataclass
class _Vectors:
    """One photo's vectors: the frame (``None`` when not asked), one per crop box and one per
    region box in the order asked."""

    frame: np.ndarray | None
    crops: Sequence[np.ndarray] | np.ndarray
    regions: Sequence[Sequence[float] | np.ndarray] | np.ndarray


async def _cpu_vectors(
    pe: PEEncoder | Any,
    img: Image.Image,
    crop_boxes: list[Sequence[float]],
    region_boxes: list[Sequence[float]],
    *,
    frame: bool,
) -> _Vectors:
    whole = await pe.embed_whole_frame_image(img) if frame else None
    crops = await run_cpu(crop_arrays, img, crop_boxes) if crop_boxes else []
    regions = await run_cpu(crop_arrays, img, region_boxes) if region_boxes else []
    return _Vectors(
        frame=whole,
        crops=await pe.embed_crops(crops, max_batch=_BATCH) if crops else [],
        regions=await pe.embed_crops(regions, max_batch=_BATCH) if regions else [],
    )


def _key(box: Sequence[float]) -> tuple[float, ...]:
    return tuple(float(v) for v in box)


async def _gpu_vectors(
    gpu: GpuEmbedRoute,
    photo: PhotoFile,
    crop_boxes: list[Sequence[float]],
    region_boxes: list[Sequence[float]],
    *,
    frame: bool,
) -> _Vectors | None:
    """The GPU decode's vectors (a box asked twice, crop and region, is embedded once), or
    ``None`` when this photo takes the CPU path."""
    keys = list(dict.fromkeys(_key(b) for b in [*crop_boxes, *region_boxes]))
    found = await embed_on_gpu(gpu, photo, keys)
    if found is None:
        return None
    row = {k: found.boxes[i] for i, k in enumerate(keys)}
    return _Vectors(
        frame=found.frame if frame else None,
        crops=[row[_key(b)] for b in crop_boxes],
        regions=[row[_key(b)] for b in region_boxes],
    )


async def _target_vectors(
    pe: PEEncoder | Any,
    gpu: GpuEmbedRoute | None,
    path: str,
    crop_boxes: list[Sequence[float]],
    region_boxes: list[Sequence[float]],
    *,
    frame: bool,
) -> _Vectors | None:
    """The vectors of the photo at ``path``, or ``None`` when it cannot be read or decoded. The GPU
    route sends the engine the photo's key; the bytes are read here only for the CPU path."""
    if gpu is not None:
        photo = await _photo_file(path)
        if photo is None:
            return None
        found = await _gpu_vectors(gpu, photo, crop_boxes, region_boxes, frame=frame)
        if found is not None:
            return found
    data = await asyncio.to_thread(_read_image, path)
    if data is None:
        return None
    img = await asyncio.to_thread(_decode_image, data, path)
    if img is None:
        return None
    return await _cpu_vectors(pe, img, crop_boxes, region_boxes, frame=frame)


async def _bulk_update(
    opensearch: AsyncOpenSearch, index: str, docs: list[tuple[str, dict[str, Any]]]
) -> None:
    for start in range(0, len(docs), 500):
        body: list[dict[str, Any]] = []
        for doc_id, fields in docs[start : start + 500]:
            body.append({'update': {'_index': index, '_id': doc_id}})
            body.append({'doc': fields})
        resp = await opensearch.bulk(body=body, refresh=False)
        if isinstance(resp, dict) and resp.get('errors'):
            raise RuntimeError(f'embedding bulk update failed: {str(resp.get("items"))[:300]}')


async def _write_item_vectors(
    opensearch: AsyncOpenSearch,
    index: str,
    fields: dict[str, dict[str, Any]],
    boxes: dict[str, Any],
) -> None:
    """Write each item's vector fields, unless its box is no longer the one embedded. A person
    who moves a box while the encoder runs has already cleared the vector of the old box; the
    conditional write lets that stand instead of putting the old box's vector on the new one, and
    a conflicting write is skipped (the item stays ``deferred`` for the next embed pass)."""

    def merge(doc_id: str, src: dict[str, Any]) -> dict[str, Any]:
        return fields[doc_id] if same_box(src.get('bbox_norm'), boxes.get(doc_id)) else {}

    await occ_skip_on_conflict_bulk(
        opensearch,
        doc_ids=list(fields),
        merger=merge,
        vector_excludes=await vector_source_excludes(),
        index=index,
        writer_id='worker:reembed',
    )


@dataclass
class _Writes:
    """What a pass writes once every image is embedded, and its counters."""

    place: bool
    """Whether crops never placed in the serving partition are placed once embedded."""
    item_fields: WriteFields
    frame_vector_field: str
    counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(
            (
                'images',
                'items',
                'crop_written',
                'frame_written',
                'region_written',
                'missing_image',
            ),
            0,
        )
    )
    items: dict[str, dict[str, Any]] = field(default_factory=dict)
    images: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    boxes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    embedded_boxes: dict[str, Any] = field(default_factory=dict)
    """The crop box each item's vector was computed from."""
    unplaced: dict[str, Any] = field(default_factory=dict)

    def add(
        self,
        target: EmbedTarget,
        boxed: list[tuple[str, dict[str, Any]]],
        work: list[tuple[str, RegionBox]],
        vectors: _Vectors,
    ) -> None:
        self.counts['images'] += 1
        self.counts['items'] += len(target.items)
        if vectors.frame is not None:
            self.images.append(
                (target.image_id, {self.frame_vector_field: float_list(vectors.frame)})
            )
            self.counts['frame_written'] += 1
        for (cid, src), vec in zip(boxed, vectors.crops, strict=True):
            update = self.items.setdefault(cid, {})
            self.embedded_boxes[cid] = src['bbox_norm']
            update[self.item_fields.vector_field] = float_list(vec)
            update[self.item_fields.state_field] = EMBEDDED
            if self.place and not src.get('cluster_partition_id'):
                self.unplaced[cid] = vec
            self.counts['crop_written'] += 1
        for (cid, box), region_vec in zip(work, vectors.regions, strict=True):
            self.boxes.setdefault(cid, []).append(entry_for(box, region_vec))
            self.counts['region_written'] += 1


async def reembed_items(
    opensearch: AsyncOpenSearch,
    pe: PEEncoder | Any,
    targets: list[EmbedTarget],
    *,
    parts: frozenset[str] = ALL_PARTS,
    only_missing: bool = False,
    place_in_clusters: bool = True,
    gpu: GpuEmbedRoute | None = None,
    gate: asyncio.Semaphore | None = None,
) -> dict[str, int]:
    """Recompute the vectors named by ``parts`` (``crop``, ``frame``,
    ``region``) for every target; ``only_missing`` limits the region part to
    boxes with no valid stored vector; ``place_in_clusters`` false leaves the
    newly embedded crops out of the clusters; ``gpu`` sends photos at or above
    the ingest size gate to the GPU decode; ``gate`` bounds the images in flight (default: its own, one
    per call). Returns counters:
    ``images``, ``items``, ``crop_written``, ``frame_written``,
    ``region_written`` and ``missing_image`` (path unservable or unreadable).
    """
    await require_encoder_for(
        *(t for part, t in (('crop', Target.ITEM), ('region', Target.BOX)) if part in parts)
    )
    cfg = get_curation_config()
    writes = _Writes(
        'crop' in parts and place_in_clusters, await item_write_fields(), await frame_vector_field()
    )
    gate = gate or new_image_gate()

    async def embed_target(target: EmbedTarget) -> None:
        if not target_has_work(target, parts, only_missing=only_missing):
            return
        boxed = [
            (cid, s)
            for cid, s in target.items
            if 'crop' in parts and s.get('bbox_norm') and cid not in target.skip_crop
        ]
        work = [
            (cid, box)
            for cid, s in target.items
            if 'region' in parts
            for box in (missing_boxes(s) if only_missing else embeddable(read_boxes(s)))
        ]
        async with gate:
            vectors = await _target_vectors(
                pe,
                gpu,
                target.image_path,
                [s['bbox_norm'] for _, s in boxed],
                [box.bbox_norm for _, box in work],
                frame='frame' in parts,
            )
        if vectors is None:
            writes.counts['missing_image'] += 1
            return
        writes.add(target, boxed, work, vectors)

    # Images run side by side so the encoder client can pack their crops into shared engine
    # batches; a failure still ends the pass before anything is written, as it did serially.
    # The loop thread was the limit (#259): crop, resize and pack on the pool, whatever the size.
    with offload_always():
        outcomes = await asyncio.gather(*(embed_target(t) for t in targets), return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome

    if writes.unplaced:
        placements = await place_vectors(
            list(writes.unplaced), np.asarray(list(writes.unplaced.values()), dtype=np.float32)
        )
        for placement in placements:
            writes.items[placement.item_id].update(placement_fields(placement))
    await near_dup_pending.enqueue_pending_bound('item', writes.items, 'vector_changed')
    await near_dup_pending.enqueue_pending_bound(
        'image', [doc_id for doc_id, _ in writes.images], 'vector_changed'
    )
    await _write_item_vectors(opensearch, cfg.items_index, writes.items, writes.embedded_boxes)
    await _bulk_update(opensearch, cfg.images_index, writes.images)
    if writes.boxes:
        await write_box_embeddings(opensearch, index=cfg.items_index, by_crop=writes.boxes)
    return writes.counts


__all__ = ['ALL_PARTS', 'EmbedTarget', 'new_image_gate', 'reembed_items', 'target_has_work']
