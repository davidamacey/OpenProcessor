"""Region cluster cards: the clusters of the serving region-box partition, each with its
representative boxes (``GET /regions/clusters``).

Clusters hold *boxes*: a card's ``size`` is the items with at least one box in the cluster,
``box_count`` the boxes in it. The cards and each cluster's best boxes are read from the record by
joining the partition's memberships to the boxes and items
(:mod:`src.db.repos.region_cluster_reads`); the representatives are then read as full wire rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id, project_api_base
from src.db.repos import photo_reads, region_cluster_reads as reads
from src.db.session import project_tx
from src.domain.wire_ids import to_wire
from src.services.curation.clustering.pool_snapshot import GOOD_BOX_STATES
from src.services.curation.image_facts import region_thumbnail_url
from src.services.curation.region_box_page import rows_for_pairs
from src.services.curation.wire import display_name_of


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def region_cluster_cards(
    session: AsyncSession,
    *,
    max_clusters: int,
    per_cluster: int,
    max_rank: int | None,
) -> list[dict[str, Any]]:
    """The cluster cards, largest first. Frozen test-holdout items and boxes that are not good
    (proposed or accepted) never count; no served partition answers an empty list."""
    project = current_project_id()
    async with project_tx(session, project):
        parts = await reads.serving_partitions(session, project)
        cards = await reads.region_cards(
            session,
            project,
            parts,
            states=GOOD_BOX_STATES,
            max_rank=max_rank,
            max_clusters=max_clusters,
        )
        reps = await reads.region_representatives(
            session,
            project,
            parts,
            [c.cluster_uid for c in cards],
            states=GOOD_BOX_STATES,
            max_rank=max_rank,
            per_cluster=per_cluster,
        )
        keys = await photo_reads.crop_cache_keys(
            session, project, [to_wire(c) for ids in reps.values() for c, _box in ids]
        )
    base = project_api_base()
    clusters: list[dict[str, Any]] = []
    rep_pairs: list[tuple[str, str | None, dict[str, Any]]] = []
    for card in cards:
        pairs = [(to_wire(crop_id), box_id) for crop_id, box_id in reps.get(card.cluster_uid, [])]
        rep_pairs.extend((crop_id, box_id, {}) for crop_id, box_id in pairs)
        named = display_name_of(
            {'class_name': card.top_class, 'detector_class_name': card.top_detector}, ''
        )
        clusters.append(
            {
                'cluster_uid': str(card.cluster_uid),
                'size': card.size,
                'box_count': card.box_count,
                'display_name': named['display_name'],
                'display_name_kind': named['display_name_kind'],
                'validated_count': card.validated,
                'representative_crop_ids': [crop_id for crop_id, _box_id in pairs],
                'representative_box_ids': [box_id for _crop_id, box_id in pairs],
                'representative_thumb_urls': [
                    region_thumbnail_url(base, crop_id, box_id, keys[crop_id])
                    for crop_id, box_id in pairs
                ],
            }
        )
    rows = await rows_for_pairs(session, project, rep_pairs)
    by_key = {(r['crop_id'], r['region_box_id']): r for r in rows}
    for c in clusters:
        c['representatives'] = [
            by_key[key]
            for key in zip(c['representative_crop_ids'], c['representative_box_ids'], strict=True)
            if key in by_key
        ]
    return clusters
