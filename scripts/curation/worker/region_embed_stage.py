"""Per-box region-embedding stage for the curation detection worker.

Embeds (PE-Core, 1024-d, L2-normalized) every box a pass accepted -- the
live counterpart to the re-index of the box space, which catches boxes
that arrived without one (human-drawn boxes, items accepted before this
stage existed). Region clustering and
``GET /regions/suspected_false_positives``
(:mod:`src.services.clustering.region_fp`) key off
these vectors.

The frame engine makes the vectors: it reads the stored photo by its key, cuts each box by the
stored rectangle (the cut the ``embed`` reprocess scope makes) and answers one vector per box,
never from the item-crop JPEG (a JPEG round trip moves the vector of a small box, #360). A photo
is one engine call for all of its boxes; no picture reaches Python.

Box ids are only final inside the write (``prepare_region_write`` plans them in
the writer's transaction), so this stage keys its vectors by the box's pre-write
id (``_ItemTask.box_vectors``); the writer maps them onto the final ids and
stores them in the same transaction as the box list.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients.pe_encoder import _l2_normalize
from src.core.logging import get_logger
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services.curation.engine_detect import photo_file_for_key
from src.services.curation.ingest_gpu_decode import call_frame_engine, crop_embed_spec
from src.services.detection.crop_quality import BoxQuality, box_quality
from src.services.library.encoder_choice import project_encoder
from src.utils.task_group import run_all


if TYPE_CHECKING:
    from scripts.curation.worker.state import _ItemTask
    from src.domain.region_boxes import RegionBox
    from src.services.core_encoder import CoreEncoder

logger = get_logger('curation_worker')

#: Photos sent to the engine at once by one flush.
ENGINE_CALLS_IN_FLIGHT = 8


def _plan(encoder: CoreEncoder | None) -> wire.EnginePlan:
    """The engine plan of one box-embed call: the bound project's crop encoder (``encoder``, a
    library's own choice; ``None``, a workspace's PE)."""
    return wire.EnginePlan(branches=('embed_crops',), crop_embed=crop_embed_spec(encoder))


def _accepted_boxes(task: _ItemTask) -> list[RegionBox]:
    """The boxes this pass resolved to ``accepted``, when the item crop is
    loaded (a rejected or proposed box is never embedded)."""
    if task.crop_jpeg is None or not task.pending_boxes:
        return []
    return [b for b in task.pending_boxes if b.state == 'accepted']


async def _photo_vectors(
    engine: Any,
    plan: wire.EnginePlan,
    storage_key: str,
    boxes: list[RegionBox],
    slots: asyncio.Semaphore,
) -> tuple[np.ndarray, list[BoxQuality | None]] | None:
    """The vectors of ``boxes`` of the photo ``storage_key``, one row per box, with each box's measures
    (``None`` for a box the engine counted no pixel in); ``None`` when the
    engine cannot read the photo or answers the wrong rows (those boxes carry no vector; the
    backfill picks them up). Any exception of one photo stays with that photo, so one bad source
    never fails the flush or the writer behind it (#374); cancellation still propagates."""
    async with slots:
        try:
            photo = await photo_file_for_key(storage_key)
            if photo is None:
                return None
            rows = np.asarray([b.bbox_norm for b in boxes], np.float64).reshape(-1, 4)
            answer = await call_frame_engine(engine, photo, plan, rows, caller='region_embed')
            if isinstance(answer, str):
                return None
            vectors = np.asarray(answer.outputs[engine_out.CROP_EMBEDDINGS], np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(boxes):
                return None
            blur = np.asarray(answer.outputs[engine_out.BLUR_SUMS]).reshape(-1, 3)
            exposure = np.asarray(answer.outputs[engine_out.BOX_EXPOSURE]).reshape(-1, 3)
            if blur.shape[0] != len(boxes) + 1 or exposure.shape[0] != blur.shape[0]:
                return None
            measures = [box_quality(b, e) for b, e in zip(blur[1:], exposure[1:], strict=True)]
            return np.asarray(_l2_normalize(vectors)), measures
        except Exception as exc:
            logger.warning(
                'region_embed_photo_failed',
                key=storage_key,
                n_boxes=len(boxes),
                error_type=type(exc).__name__,
                error=str(exc),
                exc_info=True,
            )
            return None


async def embed_written_regions(tasks: list[_ItemTask], engine: Any) -> None:
    """Set ``task.box_vectors[box_id]`` for every accepted box of every task, one engine call per
    photo (``engine`` is the frame-engine pool).

    Best-effort: a photo the engine cannot answer is logged and skipped -- those boxes carry no
    vector (the backfill script picks them up on its next run), but the flush this stage feeds
    into must never fail because of it.
    """
    by_path: dict[str, list[tuple[_ItemTask, RegionBox]]] = defaultdict(list)
    for t in tasks:
        for b in _accepted_boxes(t):
            by_path[t.storage_key].append((t, b))
    slots = asyncio.Semaphore(ENGINE_CALLS_IN_FLIGHT)
    paths = list(by_path)
    plan = _plan(await project_encoder())
    found = await run_all(
        [_photo_vectors(engine, plan, p, [b for _, b in by_path[p]], slots) for p in paths]
    )
    for path, answered in zip(paths, found, strict=True):
        if answered is None:
            continue
        vectors, measures = answered
        for (t, b), vector, measure in zip(by_path[path], vectors, measures, strict=True):
            t.box_vectors[b.box_id] = np.asarray(vector, dtype=float).tolist()
            if measure is not None:
                t.box_quality[b.box_id] = measure


__all__ = ['ENGINE_CALLS_IN_FLIGHT', 'embed_written_regions']
