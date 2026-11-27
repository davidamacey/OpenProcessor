"""The ``embed`` scope: recompute derived vectors.

Embeddings are derived data, not labels, so locked items are included. Per
item: the crop vector in the primary item space and one vector per embeddable
box (accepted and false-positive) in the primary box space; per image: the
whole-frame vector in the primary frame space. Each is stored through the
record (:mod:`~src.db.repos.vectors`), against the revision its box stood at.
Class fields and cluster membership are never written.

``reembed_items`` is the one function behind the ``embed`` reprocess scope, the inline embed of
a drawn or edited box and the box refresh.
Every photo goes to the frame engine by its stored key
(:mod:`~src.services.curation.reprocess_gpu_embed`); Python decodes no pixels. An engine that
cannot take the call raises ``EngineUnavailableError``; a photo it cannot read counts
``missing_image``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id, current_project_key
from src.core.logging import get_logger
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.items import item_keys_by_crop_id, lock_items
from src.db.repos.photos import photo_keys_by_image_id
from src.db.repos.reindex_reads import docs_by_keys
from src.db.repos.vectors import (
    VectorRow,
    box_keys_of_items,
    missing_vector_tables,
    replace_box_vectors,
    replace_vectors,
)
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.region_boxes import read_boxes
from src.services.curation.engine_detect import photo_file_for_key
from src.services.curation.region_box_edits import same_box
from src.services.curation.region_box_embeddings import embeddable, missing_boxes
from src.services.curation.reprocess_gpu_embed import embed_on_gpu
from src.services.embedding_spaces.encoder_guard import require_encoder_for
from src.services.near_duplicates import pending as near_dup_pending
from src.utils.vectors import float_list


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    import numpy as np
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow
    from src.domain.content_ref import PhotoFile
    from src.domain.region_boxes import RegionBox
    from src.services.curation.reprocess_gpu_embed import EmbedSpecs, GpuEmbedRoute

logger = get_logger(__name__)

ALL_PARTS = frozenset({'crop', 'frame', 'region'})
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
    storage_key: str
    """The photo's key; the engine reads it through the front by this key."""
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


@dataclass
class _Vectors:
    """One photo's vectors: the frame (``None`` when not asked), one per crop box and one per
    region box in the order asked."""

    frame: np.ndarray | None
    crops: Sequence[np.ndarray] | np.ndarray
    regions: Sequence[Sequence[float] | np.ndarray] | np.ndarray


def _key(box: Sequence[float]) -> tuple[float, ...]:
    return tuple(float(v) for v in box)


async def _target_vectors(
    gpu: GpuEmbedRoute,
    photo: PhotoFile,
    crop_boxes: list[Sequence[float]],
    region_boxes: list[Sequence[float]],
    *,
    frame: bool,
    specs: EmbedSpecs | None = None,
) -> _Vectors | None:
    """The vectors of ``photo`` (a box asked twice, crop and region, is embedded once), or ``None``
    when the engine cannot decode it. The engine reads the photo by its key; no bytes are read here.
    ``specs`` names the encoders when the caller binds no project (the re-index job)."""
    keys = list(dict.fromkeys(_key(b) for b in [*crop_boxes, *region_boxes]))
    found = await embed_on_gpu(gpu, photo, keys, frame=frame, specs=specs)
    if found is None:
        return None
    row = {k: found.boxes[i] for i, k in enumerate(keys)}
    return _Vectors(
        frame=found.frame,
        crops=[row[_key(b)] for b in crop_boxes],
        regions=[row[_key(b)] for b in region_boxes],
    )


@dataclass
class _Writes:
    """What a pass writes once every image is embedded, and its counters."""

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
    frames: dict[str, list[float]] = field(default_factory=dict)
    """``image_id`` to its whole-frame vector."""
    crops: dict[str, tuple[Sequence[float], list[float]]] = field(default_factory=dict)
    """``crop_id`` to the box its vector was computed from and the vector."""
    boxes: dict[str, list[tuple[str, Sequence[float], list[float]]]] = field(default_factory=dict)
    """``crop_id`` to ``(box_id, box, vector)`` of each region box embedded."""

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
            self.frames[target.image_id] = float_list(vectors.frame)
            self.counts['frame_written'] += 1
        for (cid, src), vec in zip(boxed, vectors.crops, strict=True):
            self.crops[cid] = (src['bbox_norm'], float_list(vec))
            self.counts['crop_written'] += 1
        for (cid, box), region_vec in zip(work, vectors.regions, strict=True):
            self.boxes.setdefault(cid, []).append(
                (box.box_id, box.bbox_norm, float_list(region_vec))
            )
            self.counts['region_written'] += 1


async def _space_of(session: AsyncSession, project: uuid.UUID, target: Target) -> SpaceRow:
    space = await get_primary_space(session, project, target)
    if space is None or await missing_vector_tables(session, current_project_key(), [space]):
        raise EmbeddingSpaceError(
            'embedding_space_not_found',
            f'the project has no {target.value} vector table',
            status=404,
        )
    return space


async def _write_crops(
    session: AsyncSession,
    project: uuid.UUID,
    crops: dict[str, tuple[Sequence[float], list[float]]],
    keys: dict[str, int],
) -> None:
    """Replace each item's vector, unless its box is no longer the one embedded. A person who moves
    a box while the encoder runs has already cleared the vector of the old box; the check lets that
    stand instead of putting the old box's vector on the new one (the item stays without a vector
    for the next embed pass). The vector is stored against the token of the box read under its lock."""
    space = await _space_of(session, project, Target.ITEM)
    docs = {
        d.key: d for d in await docs_by_keys(session, project, Target.ITEM, sorted(keys.values()))
    }
    rows = [
        VectorRow(keys[cid], vector, docs[keys[cid]].input_rev)
        for cid, (box, vector) in crops.items()
        if cid in keys and keys[cid] in docs and same_box(box, docs[keys[cid]].bbox)
    ]
    await replace_vectors(session, project, current_project_key(), space, rows)


async def _write_regions(
    session: AsyncSession,
    project: uuid.UUID,
    boxes: dict[str, list[tuple[str, Sequence[float], list[float]]]],
    keys: dict[str, int],
) -> None:
    """Replace the vector of each region box that still has the geometry it was embedded at."""
    space = await _space_of(session, project, Target.BOX)
    box_keys = await box_keys_of_items(session, keys.values())
    wanted = {
        box_keys[(keys[cid], box_id)]: (box, vector)
        for cid, entries in boxes.items()
        if cid in keys
        for box_id, box, vector in entries
        if (keys[cid], box_id) in box_keys
    }
    docs = {d.key: d for d in await docs_by_keys(session, project, Target.BOX, sorted(wanted))}
    await replace_box_vectors(
        session,
        project,
        space.space_key,
        [(k, v) for k, (box, v) in wanted.items() if k in docs and same_box(box, docs[k].bbox)],
    )


async def _write_vectors(writes: _Writes) -> None:
    """Store the pass's vectors through the record, in one transaction: the items it touches are
    locked first, in key order, as every other writer of their vectors does."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await item_keys_by_crop_id(session, project, {*writes.crops, *writes.boxes})
        await lock_items(session, sorted(keys.values()))
        if writes.crops:
            await _write_crops(session, project, writes.crops, keys)
        if writes.boxes:
            await _write_regions(session, project, writes.boxes, keys)
        if writes.frames:
            space = await _space_of(session, project, Target.FRAME)
            photos = await photo_keys_by_image_id(session, project, writes.frames)
            await replace_vectors(
                session,
                project,
                current_project_key(),
                space,
                [VectorRow(photos[i], v, 0) for i, v in writes.frames.items() if i in photos],
            )


async def reembed_items(
    gpu: GpuEmbedRoute,
    targets: list[EmbedTarget],
    *,
    parts: frozenset[str] = ALL_PARTS,
    only_missing: bool = False,
    gate: asyncio.Semaphore | None = None,
) -> dict[str, int]:
    """Recompute the vectors named by ``parts`` (``crop``, ``frame``,
    ``region``) for every target; ``only_missing`` limits the region part to
    boxes with no valid stored vector; ``gpu`` is the frame-engine route every photo goes
    to; ``gate`` bounds the images in flight (default: its own, one
    per call). Returns counters:
    ``images``, ``items``, ``crop_written``, ``frame_written``,
    ``region_written`` and ``missing_image`` (path unservable or unreadable).
    """
    await require_encoder_for(
        *(t for part, t in (('crop', Target.ITEM), ('region', Target.BOX)) if part in parts)
    )
    writes = _Writes()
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
        photo = await photo_file_for_key(target.storage_key)
        if photo is None:
            writes.counts['missing_image'] += 1
            return
        async with gate:
            vectors = await _target_vectors(
                gpu,
                photo,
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
    outcomes = await asyncio.gather(*(embed_target(t) for t in targets), return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome

    await near_dup_pending.enqueue_pending_bound('item', writes.crops, 'vector_changed')
    await near_dup_pending.enqueue_pending_bound('image', writes.frames, 'vector_changed')
    await _write_vectors(writes)
    return writes.counts


__all__ = ['ALL_PARTS', 'EmbedTarget', 'new_image_gate', 'reembed_items', 'target_has_work']
