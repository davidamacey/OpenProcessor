"""The pool a diverse selection draws from: the request's scope as one item filter over the record.

A scope names a cluster, a review tab and the Workspace item filter; they intersect. The cluster and
the tab become fields of the :class:`~src.domain.item_filter.ItemFilter` (so the one filter SQL,
:func:`src.db.queries.item_filter.item_filter_sql`, answers for them, and a family that has not moved
to the record refuses with :class:`~src.db.queries.item_filter.FilterNotMovedError`). The frozen
test holdout is never in the pool, whatever the filter asks; set-aside items stay out unless the
filter's review status asks for them. A selection is a training-adjacent read: it must not leak the
holdout into what is labelled next.

The router and the queued job both build the pool from the same plain values, so a job rebuilds the
filter from the scope stored in its parameters.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter import (
    FilterSql,
    item_filter_sql,
    refuse_pending,
    visibility_clauses,
)
from src.db.repos.item_reads import resolve_scope
from src.domain.item_filter import ItemFilter


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class PoolScope:
    """The merged item filter and the conjuncts that are not filter fields (the visibility)."""

    item_filter: ItemFilter
    extra: tuple[str, ...]


def pool_scope(
    *, item_filter: ItemFilter | None, review_tab: str | None, cluster_uid: uuid.UUID | None
) -> PoolScope:
    """The scope of a request as an item filter. Raises ``ValueError`` (a refusal, 400) for a tab that
    contradicts the filter's own, a malformed value, or a filter family that has not moved."""
    base = item_filter or ItemFilter()
    update: dict[str, Any] = {}
    if review_tab is not None:
        if base.review_tab not in (None, review_tab):
            msg = (
                f'review_tab {review_tab!r} contradicts item_filter.review_tab {base.review_tab!r}'
            )
            raise ValueError(msg)
        update['review_tab'] = review_tab
    if cluster_uid is not None:
        update['cluster_uids'] = [*base.cluster_uids, cluster_uid]
    merged = base.model_copy(update=update)
    refuse_pending(merged)
    include_excluded = item_filter is None or 'excluded' in merged.review_status
    return PoolScope(
        merged, tuple(visibility_clauses(include_test=False, include_excluded=include_excluded))
    )


def pool_scope_of(stored: Mapping[str, Any]) -> PoolScope:
    """:func:`pool_scope` of the scope a job stored (``SelectDiverseScope`` dumped as JSON)."""
    item_filter = stored.get('item_filter')
    cluster_uid = stored.get('cluster_uid')
    return pool_scope(
        item_filter=None if item_filter is None else ItemFilter.model_validate(item_filter),
        review_tab=stored.get('review_tab'),
        cluster_uid=None if cluster_uid is None else uuid.UUID(str(cluster_uid)),
    )


async def pool_where(session: AsyncSession, project_id: uuid.UUID, scope: PoolScope) -> FilterSql:
    """The scope as SQL over ``item_state s``, for a session inside ``project_tx``. ``ValueError``
    for a malformed band, area or id."""
    resolved = await resolve_scope(session, project_id, scope.item_filter)
    return item_filter_sql(scope.item_filter, resolved, extra=scope.extra)
