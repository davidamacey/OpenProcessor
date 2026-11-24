"""``/clusters`` on the built-in ``core`` library: the serving clustering run of its item space.

``vehicles`` and ``people`` are the items of those detector categories (the class names of
:mod:`src.domain.object_classes`); a cluster of the index is a cluster of the serving run that
holds at least one of them, and ``cluster_id`` is the cluster's display number in that run. A run
is served only in the primary item space of ``OP_CORE_ENCODER`` (the encoder rule), so a run made
in the other encoder's space answers as "no run yet". Cluster sizes are read from the kept cluster
summaries (``sum_cluster_class_now``), which count the live members of a cluster: not excluded and not
held out, as every cluster card does. Nothing is estimated and nothing is padded with a default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.repos import core_cluster_reads as reads, core_reads as photo_reads
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.object_classes import DetectionCategory, index_of_name, names_of_category
from src.domain.wire_ids import public_image_id
from src.services.core_paging import keyset_page, require_depth
from src.services.core_search import image_path_of
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library.exclusion_filters import ViewFilter, view_filter, visible_photo_keys


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

INDEX_CATEGORY = {
    'vehicles': DetectionCategory.VEHICLE,
    'people': DetectionCategory.PERSON,
}
TOP_CLUSTERS = 100
"""Clusters listed by ``GET /clusters/stats/{index}``, largest first."""
COUNT_CAP = 100_000
"""Clusters read for one index (a run holds far fewer)."""
IMBALANCE_LIMIT = 10.0
"""The largest cluster may be this many times the smallest before a new run is advised."""
UNPLACED_LIMIT = 0.5
"""A new run is advised when the items the run did not place exceed this share of those it did.
The old per-index ``rebalance_threshold`` of the FAISS clustering was 0.5 for all four indexes
(commit 66a5ca0c9, ``clustering_models.py``); the value is kept."""


@dataclass(frozen=True)
class IndexScope:
    """What one request reads: the serving run and the class ids of the index's category."""

    run: reads.ServingRun | None
    class_ids: list[int]
    category_items: int
    """Live items (not excluded, not held out) of the category on photos in view, the base of
    ``unplaced``."""
    view: ViewFilter
    """The library's exclusion view, read once per request."""


@dataclass(frozen=True)
class ClusterStats:
    run: reads.ServingRun
    sizes: list[tuple[int, int]]
    """``(display_no, live items)`` largest first, at most :data:`COUNT_CAP` clusters."""
    in_clusters: int
    unplaced: int
    """Live items of the category the run holds no cluster for (never placed, or left unclustered)."""


@dataclass(frozen=True)
class MemberView:
    image_id: str
    image_path: str
    cluster_distance: float | None
    score: float | None
    class_id: int


async def _scope(session: AsyncSession, index: str) -> IndexScope:
    space = await embedding_space(Target.ITEM)
    project = current_project_id()
    names = names_of_category(INDEX_CATEGORY[index])
    async with project_tx(session, project):
        run = await reads.serving_run(session, project, space.vector_field)
        class_ids = await photo_reads.class_ids_of(session, project, names)
        view = await view_filter(session, project)
        items = await reads.category_items(
            session, project, class_ids, view.on('s.photo_key'), view.params
        )
    return IndexScope(run, class_ids, items, view)


async def _stats(session: AsyncSession, scope: IndexScope) -> ClusterStats | None:
    if scope.run is None or scope.run.filling or not scope.class_ids:
        # a run still being counted has no sizes yet; a partial number would read as a real one
        return None
    async with project_tx(session, current_project_id()):
        counts = await reads.category_counts(
            session,
            scope.run.partition_id,
            scope.class_ids,
            COUNT_CAP,
            scope.view.on('s.photo_key'),
            scope.view.params,
        )
    sizes = list(counts.items())
    in_clusters = sum(n for _, n in sizes)
    return ClusterStats(scope.run, sizes, in_clusters, max(0, scope.category_items - in_clusters))


async def cluster_stats(session: AsyncSession, index: str) -> ClusterStats | None:
    """The clusters of the index in the serving run; ``None`` while no run serves the index."""
    return await _stats(session, await _scope(session, index))


@dataclass(frozen=True)
class Balance:
    imbalance_ratio: float
    empty_ratio: float
    unplaced: int
    needs_rebalance: bool
    reason: str | None


def balance_of(stats: ClusterStats) -> Balance:
    """Whether the serving run still fits the index: cluster sizes within
    :data:`IMBALANCE_LIMIT`, and not too many items outside its clusters. A cluster of a run is
    never empty (``partition_clusters.size > 0``), so ``empty_ratio`` is always 0."""
    sizes = [n for _, n in stats.sizes]
    ratio = max(sizes) / min(sizes) if sizes else 1.0
    placed = max(stats.in_clusters, 1)
    reason = None
    if ratio > IMBALANCE_LIMIT:
        reason = f'High imbalance: max cluster is {ratio:.1f}x larger than min'
    elif stats.unplaced / placed > UNPLACED_LIMIT:
        reason = f'Significant new data: {stats.unplaced} items are outside the run'
    return Balance(ratio, 0.0, stats.unplaced, reason is not None, reason)


async def cluster_members(
    session: AsyncSession, index: str, cluster_no: int, page: int, size: int
) -> list[MemberView] | None:
    """One page of a cluster's visible items, best score first, by a keyset walk; ``None`` when no
    run serves the index or the run has no such cluster."""
    require_depth(page, size)
    scope = await _scope(session, index)
    if scope.run is None or not scope.class_ids:
        return None
    run, ids = scope.run, scope.class_ids
    project = current_project_id()
    async with project_tx(session, project):
        uid = await reads.cluster_uid_of(session, run.partition_id, cluster_no)
        if uid is None:
            return None
        rows = await keyset_page(
            lambda after, limit: reads.members_after(
                session, run.partition_id, uid, ids, after, limit
            ),
            lambda row: (row.score, row.item_key),
            page=page,
            size=size,
        )
        # the page is walked in the stored order; a member on a photo an exclusion rule hides is
        # left out of it, so a page may hold fewer members than ``size``
        kept = await visible_photo_keys(session, project, [r.photo_key for r in rows])
        photos = await photo_reads.photos_by_keys(session, project, kept)
    views = []
    for r in rows:
        if (photo := photos.get(r.photo_key)) is None:
            continue
        views.append(
            MemberView(
                image_id=public_image_id(photo.source_identifier, photo.image_id),
                image_path=image_path_of(photo),
                cluster_distance=None if r.score is None else 1.0 - r.score,
                score=r.detector_confidence,
                class_id=index_of_name(r.class_name),
            )
        )
    return views
