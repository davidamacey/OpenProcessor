"""The raw-label review endpoints (``GET /review/unmatched_terms``, ``GET /review/raw_label_clusters``):
the statements are :mod:`src.db.repos.raw_labels`; this module shapes their rows for the wire."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from src.db.repos import raw_labels
from src.db.session import project_tx


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def unmatched_terms(
    session: AsyncSession, project_id: uuid.UUID, size: int
) -> dict[str, Any]:
    """The ``size`` raw labels most often given to an unresolved answer, and the items that hold one."""
    async with project_tx(session, project_id):
        total = await raw_labels.unmatched_total(session, project_id)
        terms = await raw_labels.unmatched_terms(session, project_id, size=size)
    return {
        'total_unmatched': total,
        'top_terms': [{'label': label, 'count': count} for label, count in terms],
    }


def _cluster(rows: list[raw_labels.ClusteredLabel], samples: int) -> dict[str, Any]:
    first = rows[0]
    per_label: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    for row in rows:
        per_label[row.raw_label] += row.n
        if row.class_name is not None:
            classes[row.class_name] += row.n
    # Most common first; a tie by name, so the same data always answers the same.
    ranked_labels = sorted(per_label.items(), key=lambda kv: (-kv[1], kv[0]))
    parent = min(classes.items(), key=lambda kv: (-kv[1], kv[0]))[0] if classes else None
    return {
        'label_cluster_id': first.label_cluster_id,
        'cluster_name': first.cluster_name or f'cluster_{first.label_cluster_id}',
        'n_crops': sum(per_label.values()),
        'n_unmatched': sum(row.n_unmatched for row in rows),
        'sample_terms': [{'label': k, 'count': n} for k, n in ranked_labels[:samples]],
        'parent_class_suggestion': parent,
    }


async def raw_label_clusters(
    session: AsyncSession, project_id: uuid.UUID, size: int, samples_per_cluster: int
) -> dict[str, Any]:
    """The ``size`` largest clusters of raw labels, each with its biggest labels and the registry
    class its resolved answers most often name."""
    async with project_tx(session, project_id):
        rows = await raw_labels.raw_label_clusters(session, project_id)
    by_cluster: dict[int, list[raw_labels.ClusteredLabel]] = {}
    for row in rows:
        by_cluster.setdefault(row.label_cluster_id, []).append(row)
    clusters = sorted(
        (_cluster(group, samples_per_cluster) for group in by_cluster.values()),
        key=lambda c: (-c['n_crops'], c['cluster_name']),
    )[:size]
    return {
        'status': 'ok' if clusters else 'empty',
        'clusters': clusters,
        'hint': None
        if clusters
        else 'Run scripts/curation/cluster_raw_labels.py to cluster the raw labels if status=empty.',
    }
