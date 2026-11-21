"""The filter field the serving cluster partition answers: ``cluster_uids``, and the membership score
the cluster-fit review tabs read (15a section 2.3, 15b P8, lane S6c).

A cluster's members are the rows of ``cluster_memberships`` of the partition the project serves
(``cluster_activations.serving_partition_id`` of the item target at the class level, in the primary
embedding space). The serving partition is a scalar probe of ``uq_cluster_activations_served_key``
with the primary space's ``vector_field`` (``uq_embedding_spaces_one_primary``); an item is then asked by the
primary key ``pk_cluster_memberships`` ``(partition_id, subject_key)``, and a cluster's members by
``ix_cluster_memberships_cluster`` (X22). No serving partition makes the probe NULL, so the filter
matches nothing and a cluster-fit tab holds no row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter

FIELDS: Final = frozenset({'cluster_uids'})

SERVING_PARTITION: Final = (
    '(SELECT a.serving_partition_id FROM cluster_activations a '
    "WHERE a.project_id = :flt_project AND a.target = 'item' AND a.level = 'class' "
    'AND a.embedding_field = (SELECT sp.vector_field FROM embedding_spaces sp '
    "WHERE sp.project_id = :flt_project AND sp.target = 'item' AND sp.role = 'primary'))"
)
"""The partition the project serves: the activation of the item target's primary space (the field a
``cluster_run`` writes is that space's ``vector_field``), by the whole unique key, so it is one row
with no sort. It reads the statement's bound ``:flt_project`` (every list
statement binds it beside ``s.project_id = :flt_project``), so it does not depend on a row of the
outer query: the planner evaluates it once and reads the membership index with the answer."""


def member_score_at_most(value: float, b: Binder) -> str:
    """The item's score in its serving cluster is at most ``value``; false for an item with no
    placement or no score (a missing score is not an outlier)."""
    bound = b.bind(value, cast='real')
    return (
        'coalesce((SELECT m.score FROM cluster_memberships m '
        f'WHERE m.partition_id = {SERVING_PARTITION} AND m.subject_key = s.item_key) <= {bound}, '  # nosec B608  constants and a bound name
        'false)'
    )


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """One conjunct: the item is a member of any of the named clusters of the serving partition."""
    del scope
    if not f.cluster_uids:
        return []
    uids = b.bind([str(u) for u in f.cluster_uids], cast='uuid[]')
    member = (
        'EXISTS (SELECT 1 FROM cluster_memberships m '
        f'WHERE m.partition_id = {SERVING_PARTITION} AND m.cluster_uid = ANY({uids}) '  # nosec B608  constants and a bound name
        'AND m.subject_key = s.item_key)'
    )
    return [member]
