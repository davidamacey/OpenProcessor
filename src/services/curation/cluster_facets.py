"""Facet counts of one cluster's members, for the filter chips beside the crop grid.

Counted over the live members of the cluster in the serving partition (frozen holdout and ignored items
are not shown). Each count is built from the same predicate the matching filter of ``GET /crops``
applies (``detector_class_name``, ``class_source``, ``label_validated``, ``review_tab``,
``detector_conf_min`` / ``detector_conf_max``), so a chip's number is the size of the page it opens. A
review tab the record cannot count yet has no chip.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.repos import cluster_card_reads as reads
from src.db.session import project_tx
from src.services.curation.review_tabs import review_tab_label


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.clusters import ClusterFacets, ConfidenceBin, FacetCount


def _counts(found: list[tuple[str, int]]) -> list[FacetCount]:
    return [{'value': value, 'count': n, 'label': None} for value, n in found]


def facets_from_rows(cluster_uid: str, rows: reads.FacetRows) -> ClusterFacets:
    bins: list[ConfidenceBin] = [
        {'min': lo, 'max': hi, 'count': n}
        for (lo, hi), n in zip(reads.confidence_edges(), rows.confidence_bins, strict=True)
    ]
    return {
        'cluster_uid': cluster_uid,
        'total': rows.total,
        'detector_classes': _counts(rows.detector_classes),
        'class_sources': _counts(rows.class_sources),
        'validation': {'validated': rows.validated, 'unvalidated': rows.unvalidated},
        'review_tabs': [
            {'value': tab, 'count': rows.review_tabs[tab], 'label': review_tab_label(tab)}
            for tab in reads.CLUSTER_REVIEW_TABS
            if tab in rows.review_tabs
        ],
        'detector_confidence': bins,
        'detector_confidence_missing': rows.confidence_missing,
    }


async def cluster_facets(session: AsyncSession, cluster_uid: uuid.UUID) -> ClusterFacets:
    """The facets of one cluster; zeros when the project serves no partition or the cluster has no
    live member."""
    project = current_project_id()
    async with project_tx(session, project):
        serving = await reads.serving(session, project)
        rows = (
            reads.empty_facets()
            if serving is None
            else await reads.facet_rows(session, project, serving.partition_id, cluster_uid)
        )
    return facets_from_rows(str(cluster_uid), rows)
