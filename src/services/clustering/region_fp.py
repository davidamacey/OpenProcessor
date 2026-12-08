"""The region false-positive matcher: sub-type the false-positive boxes, keep one centroid per
sub-type and pull tight matches into the false-positive state.

Region false positives are a box *state* (``false_positive``), not a cluster: a box does not carry
an integer bucket or sub-cluster id. The sub-type labels (``a``, ``b``, ...) live in the centroid store's
metadata (``FalsePositiveCentroidStore``), which ``GET /regions/suspected_false_positives`` reads.
Region partitioning itself is ``cluster_run(target='region_box')``.

Everything reads the record: the vectors through the box stream, the boxes' states from ``box_state``.
The automatic pull is a *machine verdict* (``region_boxes.state`` under the analyser
:data:`FP_ANALYSER`, written through ``apply``); a person's claim on a box is folded above it, so
the pull can never turn a box a person accepted into a false positive, and a detector re-run replaces it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.region_state import RegionStatus
from src.core.logging import get_logger
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.items import lock_items
from src.db.repos.region_fp_rows import (
    ItemBoxRow,
    NoBoxSpaceError,
    box_vector_blocks,
    item_box_rows,
    item_keys_of_boxes,
)
from src.db.repos.results import ResultWrite
from src.domain.region_boxes import RegionBox, derive_status
from src.services.clustering.run import RunRefused
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.vector_stream import BoxVectorBlock
    from src.services.detection.fp_store import FalsePositiveCentroidStore


logger = get_logger(__name__)

_FALSE_POSITIVE = RegionStatus.FALSE_POSITIVE.value
FP_ANALYSER = 'fp_centroid'
"""The analyser of the pull's machine verdicts (``region_boxes.analyser_id``)."""
WRITE_ITEMS = 500
"""Items per transaction of the pull's write (the item locks are held for one chunk only)."""

FP_TARGET_SUBTYPE_SIZE = 150  # target members per FP sub-type
FP_MIN_FOR_SUBTYPES = 32  # below this, one whole-bucket centroid


def subtype_label(idx: int) -> str:
    """``0, 1, 2, ...`` as ``a, b, ..., z, aa, ab, ...``."""
    if idx < 0:
        raise ValueError('sub-type index must be >= 0')
    out = ''
    n = idx
    while True:
        out = chr(ord('a') + (n % 26)) + out
        n = n // 26 - 1
        if n < 0:
            return out


def _unit(matrix: np.ndarray) -> np.ndarray:
    """Rows re-normalised to unit length. The k-means / cosine distance math assumes unit-norm rows."""
    unit: np.ndarray = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return unit


async def _blocks(
    session: AsyncSession, project_id: uuid.UUID, *, states: Sequence[str], candidates: bool = False
) -> AsyncIterator[BoxVectorBlock]:
    """The box stream; a project with no box space has no vectors to match: the run is refused."""
    try:
        async for block in box_vector_blocks(
            session, project_id, states=states, candidates=candidates
        ):
            yield block
    except NoBoxSpaceError as exc:
        raise RunRefused(str(exc)) from exc


async def build_region_fp_centroids(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    """Sub-type the false-positive boxes via MiniBatchKMeans and persist one centroid per sub-type.

    Reads every ``false_positive`` box that has a current vector, partitions them into ``k``
    sub-types and saves the ``k`` centroids to :class:`FalsePositiveCentroidStore` with the
    sub-type labels. Sub-types are fed by *boxes*: an item's good boxes never contribute their
    vectors. MiniBatchKMeans (not AHC): no 50/2000-member bounds, since the FP set starts tiny
    and grows large. Nothing is written onto the boxes. The session is inside ``project_tx``.
    """
    from src.services.detection.fp_store import FalsePositiveCentroidStore

    blocks = [b.matrix async for b in _blocks(session, project_id, states=(_FALSE_POSITIVE,))]
    n = sum(len(b) for b in blocks)
    if n == 0:
        return {'status': 'skipped', 'reason': 'no_fp_embeddings', 'n_boxes': 0}

    x = _unit(np.concatenate(blocks))
    k = 1 if n < FP_MIN_FOR_SUBTYPES else min(max(1, round(n / FP_TARGET_SUBTYPE_SIZE)), n)

    def _fit() -> np.ndarray:
        if k == 1:
            c = x.mean(axis=0, keepdims=True)
            c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-12
            return c.astype(np.float32)
        from sklearn.cluster import MiniBatchKMeans

        km = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3, batch_size=4096)
        km.fit(x)
        # k-means centroids (an arithmetic mean of unit-norm members) are not themselves
        # unit-norm. FalsePositiveCentroidStore persists these into an IndexFlatL2 that
        # fp_store.search() maps to cosine similarity assuming every stored vector is
        # unit-norm; an un-normalized centroid silently shifts that mapping.
        return _unit(np.asarray(km.cluster_centers_, dtype=np.float32))

    centroids = await asyncio.to_thread(_fit)
    subids = [subtype_label(i) for i in range(int(k))]
    FalsePositiveCentroidStore().save(
        centroids,
        {
            'trained_at': datetime.now(UTC).isoformat(),
            'k': int(k),
            'n_boxes': n,
            'subids': subids,
            'dim': int(centroids.shape[1]),
        },
    )
    logger.info('curation_build_region_fp_centroids_done', n_boxes=n, k=int(k))
    return {'status': 'success', 'n_boxes': n, 'k': int(k), 'subids': subids}


@dataclass(frozen=True)
class Match:
    """A candidate box within the threshold of a sub-type centroid."""

    box_key: int
    crop_id: uuid.UUID
    box_id: str
    distance: float
    subid_index: int


@dataclass(frozen=True)
class Matches:
    scanned: int
    """Candidate boxes scored."""
    hits: list[Match]
    """Those within the threshold, nearest first."""


async def match_candidates(
    session: AsyncSession,
    project_id: uuid.UUID,
    store: FalsePositiveCentroidStore,
    threshold: float,
) -> Matches:
    """Score the candidate pool block by block against the loaded centroids (only the hits are kept).

    The pool is the accepted boxes with a current vector except those of a held-out item, an item a
    person verified and the boxes a person or an import owns (``region_fp_rows.CANDIDATE_WHERE``):
    the one pool behind the auto-pull and ``GET /regions/suspected_false_positives``. VLM-validated
    boxes are in it: a VLM verdict is not ground truth, so it must not shield a real false positive.
    """
    scanned = 0
    hits: list[Match] = []
    async for block in _blocks(session, project_id, states=('accepted',), candidates=True):
        scanned += len(block.keys)
        dist, idx = await asyncio.to_thread(store.search, _unit(block.matrix))
        hits.extend(
            Match(key, crop_id, box_id, float(d), int(ci))
            for key, crop_id, box_id, d, ci in zip(
                block.keys, block.crop_ids, block.box_ids, dist, idx, strict=True
            )
            if float(d) <= threshold
        )
    hits.sort(key=lambda m: (m.distance, m.box_key))
    return Matches(scanned, hits)


@dataclass(frozen=True)
class VerdictPlan:
    writes: list[ResultWrite]
    item_keys: list[int]
    n_boxes: int


def plan_verdicts(rows: Sequence[ItemBoxRow], moved: set[int], analyser_id: int) -> VerdictPlan:
    """The machine rows of the pull: each box of ``moved`` that the fold still holds as ``accepted``
    and a machine row stands behind (an import's box and a box a person has since rejected or
    deleted are left alone) becomes a ``false_positive`` row of ``region_boxes`` with its own
    ``region_seq`` and box; its item's region status is derived again from the item's whole box
    list as the fold holds it (a sibling accepted box keeps the item ``detected``) and written with
    the item's own analyser, so the region-stage grouping of the item does not change."""
    by_item: dict[int, list[ItemBoxRow]] = {}
    for row in rows:
        by_item.setdefault(row.item_key, []).append(row)
    box_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    item_keys: list[int] = []
    for item_key in sorted(by_item):
        boxes = by_item[item_key]
        flipped = [
            b
            for b in boxes
            if b.box_key in moved
            and b.state == 'accepted'
            and not b.imported
            and b.region_seq is not None
        ]
        if not flipped:
            continue
        item_keys.append(item_key)
        box_rows += [
            {
                'item_key': item_key,
                'box_id': b.box_id,
                'analyser_id': analyser_id,
                'region_seq': b.region_seq,
                'bbox': list(b.bbox),
                'state': _FALSE_POSITIVE,
            }
            for b in flipped
        ]
        keys = {b.box_key for b in flipped}
        states = [(b, _FALSE_POSITIVE if b.box_key in keys else b.state) for b in boxes]
        analyser = boxes[0].result_analyser_id
        if analyser is not None:
            stubs = [RegionBox(box_id=b.box_id, bbox_norm=b.bbox, state=s) for b, s in states]  # type: ignore[arg-type]
            result_rows.append(
                {
                    'item_key': item_key,
                    'analyser_id': analyser,
                    'status': derive_status(stubs, empty_status=RegionStatus.NO_REGION_BOX).value,
                    'verified': any(s == 'accepted' for _b, s in states),
                }
            )
    writes = [ResultWrite('region_boxes', box_rows)] if box_rows else []
    if result_rows:
        writes.append(ResultWrite('item_region_results', result_rows))
    return VerdictPlan(writes, item_keys, len(box_rows))


async def _write_chunk(
    session: AsyncSession, project_id: uuid.UUID, item_keys: Sequence[int], moved: set[int]
) -> int:
    """One transaction: lock the items, plan against what the fold holds under the locks, apply."""
    locked = await lock_items(session, item_keys)
    if not locked:
        return 0
    analyser_id = await get_or_create_analyser(
        session, kind='classifier', name=FP_ANALYSER, version='1', params={}
    )
    plan = plan_verdicts(await item_box_rows(session, locked), moved, analyser_id)
    if not plan.writes:
        return 0
    await apply(
        session,
        project_id,
        results=plan.writes,
        item_keys=plan.item_keys,
        context=await fold_context(session, project_id),
    )
    return plan.n_boxes


async def auto_assign_fp_from_centroids(
    open_session: Callable[[], AbstractAsyncContextManager[AsyncSession]],
    project_id: uuid.UUID,
    *,
    threshold: float = 0.20,
) -> dict[str, Any]:
    """Pull tight FP-centroid matches into the ``false_positive`` state as machine verdicts.

    Scores the candidate pool (:func:`match_candidates`); a box within ``threshold`` (L2 on unit-norm
    vectors) of a persisted sub-type centroid gets a ``false_positive`` machine row (see the module
    docstring), written in chunks of :data:`WRITE_ITEMS` items. Looser matches are left for the human
    ``suspected_false_positives`` review. No-op when no centroids exist. A box that is no longer
    ``accepted`` when its item is locked is left as it is. ``open_session`` yields a session inside
    ``project_tx`` that commits on exit.
    """
    from src.services.detection.fp_store import FalsePositiveCentroidStore

    store = FalsePositiveCentroidStore()
    if not store.load():
        return {
            'status': 'skipped',
            'reason': 'no_centroids',
            'n_boxes_moved': 0,
            'threshold': threshold,
        }

    async with open_session() as session:
        found = await match_candidates(session, project_id, store, threshold)
        moved = {m.box_key for m in found.hits}
        item_keys = await item_keys_of_boxes(session, sorted(moved)) if moved else []
    written = 0
    for start in range(0, len(item_keys), WRITE_ITEMS):
        async with open_session() as session:
            written += await _write_chunk(
                session, project_id, item_keys[start : start + WRITE_ITEMS], moved
            )
    logger.info(
        'curation_auto_assign_fp_done',
        n_boxes_scanned=found.scanned,
        n_boxes_matched=len(moved),
        n_boxes_moved=written,
        threshold=threshold,
    )
    return {
        'status': 'success',
        'n_boxes_scanned': found.scanned,
        'n_boxes_moved': written,
        'threshold': threshold,
    }


__all__ = [
    'FP_ANALYSER',
    'FP_MIN_FOR_SUBTYPES',
    'FP_TARGET_SUBTYPE_SIZE',
    'Match',
    'Matches',
    'VerdictPlan',
    'auto_assign_fp_from_centroids',
    'build_region_fp_centroids',
    'match_candidates',
    'plan_verdicts',
    'subtype_label',
]
