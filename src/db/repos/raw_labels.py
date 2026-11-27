"""The VLM's free-text labels and new-class proposals, read from the record (15b rows 17 and 18).

A raw label is the model's own words for an item (``class_opinions.raw_label``); ``raw_label_clusters``
groups the distinct labels of a project into candidate sub-classes (one row per label). A proposal is
an opinion with ``outcome = 'new_class_pending'`` and the name the model suggested. The statements
take a session inside ``project_tx``; ``X18`` ``ix_class_opinions_raw_label`` serves the label
reads and ``X19`` ``ix_class_opinions_proposed`` the proposal reads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql

MAX_LABEL_ROWS = 50_000
"""Most (label, class) groups one read of the clustered labels returns."""
UNMATCHED_OUTCOME = 'unmatched'
VLM_UNMATCHED_SOURCE = 'vlm_unmatched'


async def label_counts(
    session: AsyncSession, project_id: uuid.UUID, *, max_terms: int, unmatched_only: bool
) -> list[tuple[str, int]]:
    """The ``max_terms`` most used raw labels with their item counts, most used first (a tie by
    label). ``unmatched_only`` counts only the answers the registry could not resolve. One grouped
    read of ``ix_class_opinions_raw_label``."""
    unmatched = ' AND outcome = :unmatched' if unmatched_only else ''
    rows = await session.execute(
        text(
            'SELECT raw_label, count(*) AS n FROM class_opinions '  # nosec B608  fixed fragments
            f'WHERE project_id = :p AND raw_label IS NOT NULL{unmatched} '
            'GROUP BY raw_label ORDER BY count(*) DESC, raw_label LIMIT :max_terms'
        ),
        {'p': project_id, 'unmatched': UNMATCHED_OUTCOME, 'max_terms': max_terms},
    )
    return [(r.raw_label, int(r.n)) for r in rows]


async def unmatched_terms(
    session: AsyncSession, project_id: uuid.UUID, *, size: int
) -> list[tuple[str, int]]:
    """The ``size`` raw labels most often given to an answer the registry could not resolve."""
    return await label_counts(session, project_id, max_terms=size, unmatched_only=True)


async def unmatched_total(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The items whose class is an unmatched VLM answer now, from the item summary (exact, one row
    per class and source)."""
    return int(
        (
            await session.execute(
                text(
                    'SELECT coalesce(sum(n), 0)::bigint FROM sum_items_now '
                    'WHERE project_id = :p AND class_source = :source'
                ),
                {'p': project_id, 'source': VLM_UNMATCHED_SOURCE},
            )
        ).scalar_one()
    )


class ClusteredLabel(NamedTuple):
    """One raw label of a cluster, with the registry class the model matched it to (``None`` for an
    unresolved answer), the items that carry the pair and how many of them are unmatched."""

    label_cluster_id: int
    cluster_name: str
    raw_label: str
    class_name: str | None
    n: int
    n_unmatched: int


async def raw_label_clusters(session: AsyncSession, project_id: uuid.UUID) -> list[ClusteredLabel]:
    """Every clustered raw label: the labels grouped by ``ix_class_opinions_raw_label``, each joined
    to its cluster row by the table's primary key ``(project_id, raw_label)``. A label no run has
    clustered yet is left out. In cluster, then label order."""
    rows = await session.execute(
        text(
            'SELECT r.label_cluster_id, r.cluster_name, g.raw_label, g.class_name, g.n, g.n_unmatched '
            'FROM (SELECT o.raw_label, o.class_name, count(*)::bigint AS n, '
            'count(*) FILTER (WHERE o.outcome = :unmatched)::bigint AS n_unmatched '
            'FROM class_opinions o WHERE o.project_id = :p AND o.raw_label IS NOT NULL '
            'GROUP BY o.raw_label, o.class_name) g '
            'JOIN raw_label_clusters r ON r.project_id = :p AND r.raw_label = g.raw_label '
            'ORDER BY r.label_cluster_id, g.raw_label, g.class_name LIMIT :cap'
        ),
        {'p': project_id, 'unmatched': UNMATCHED_OUTCOME, 'cap': MAX_LABEL_ROWS},
    )
    return [
        ClusteredLabel(
            r.label_cluster_id, r.cluster_name, r.raw_label, r.class_name, r.n, r.n_unmatched
        )
        for r in rows
    ]


class ProposedName(NamedTuple):
    label: str
    n: int
    sample_crop_ids: list[str]


_PROPOSAL_GROUPS = (
    'SELECT g.label, g.n, ids.crop_ids FROM ('
    'SELECT o.proposed_class AS label, count(*)::bigint AS n FROM class_opinions o '
    'JOIN item_state s ON s.item_key = o.item_key AND s.project_id = :flt_project '
    "WHERE o.project_id = :flt_project AND o.outcome = 'new_class_pending' "
    'AND o.proposed_class IS NOT NULL{where} '
    'GROUP BY o.proposed_class ORDER BY count(*) DESC, o.proposed_class LIMIT :size) g '
    'CROSS JOIN LATERAL (SELECT coalesce(array_agg(c.crop_id ORDER BY c.crop_id), ARRAY[]::uuid[]) '
    'AS crop_ids FROM (SELECT s.crop_id FROM class_opinions o JOIN item_state s '
    'ON s.item_key = o.item_key AND s.project_id = :flt_project '
    "WHERE o.project_id = :flt_project AND o.outcome = 'new_class_pending' "
    'AND o.proposed_class = g.label{where} ORDER BY s.crop_id LIMIT :samples) c) ids '
    'ORDER BY g.n DESC, g.label'
)


async def proposal_groups(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql, *, size: int, samples: int
) -> list[ProposedName]:
    """The ``size`` most proposed new-class names of the queue ``where`` selects, each with its item
    count and up to ``samples`` of its items' ids (by id). Groups read ``ix_class_opinions_proposed``
    (``project_id``, ``proposed_class``), one probe of it per group for the samples."""
    clause = f' AND {where.where}' if where.where else ''
    statement = _PROPOSAL_GROUPS.format(where=clause)
    rows = await session.execute(
        text(statement),  # nosec B608  fixed fragments and bound values
        {**where.params, 'flt_project': project_id, 'size': size, 'samples': samples},
    )
    return [ProposedName(r.label, int(r.n), [to_wire(c) for c in r.crop_ids]) for r in rows]


async def proposal_named_count(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql
) -> int:
    """The items of the queue ``where`` selects that have a proposed name: the pending opinions read
    through ``ix_class_opinions_proposed``, each item probed by its primary key."""
    clause = f' AND {where.where}' if where.where else ''
    return int(
        (
            await session.execute(
                text(
                    'SELECT count(*)::bigint FROM class_opinions o '  # nosec B608  fixed fragments
                    'JOIN item_state s ON s.item_key = o.item_key AND s.project_id = :flt_project '
                    "WHERE o.project_id = :flt_project AND o.outcome = 'new_class_pending' "
                    f'AND o.proposed_class IS NOT NULL{clause}'
                ),
                {**where.params, 'flt_project': project_id},
            )
        ).scalar_one()
    )
