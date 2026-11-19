"""How many items the list pages hide, so a total lower than the dashboard's explains itself.

The frozen test holdout and human-ignored items stay out of every browse list unless asked for
(:func:`~src.services.curation.item_filter.visibility_clauses`). The counts follow the request:
they are the items that match its filter and are removed by those clauses. One size-0 ``filters``
aggregation counts them (https://docs.opensearch.org/latest/aggregations/bucket/filters/).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.curation_accessors import items_index
from src.db.repos.item_reads import HiddenResult, hidden_counts_rows


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterScope
    from src.domain.item_filter import ItemFilter


async def hidden_counts(
    opensearch: Any,
    filter_clauses: list[dict[str, Any]],
    *,
    include_test: bool,
    include_excluded: bool,
) -> dict[str, int]:
    """``{test_holdout, excluded}`` among the items matching ``filter_clauses``; a kind the page
    includes counts 0. A failed count raises: zero would read as nothing hidden."""
    named: dict[str, Any] = {}
    if not include_test:
        named['test_holdout'] = {'term': {'test_holdout': True}}
    if not include_excluded:
        named['excluded'] = {'term': {'class_excluded': True}}
    counts = {'test_holdout': 0, 'excluded': 0}
    if not named:
        return counts
    resp = await opensearch.search(
        index=items_index(),
        body={
            'size': 0,
            'query': {'bool': {'filter': filter_clauses}} if filter_clauses else {'match_all': {}},
            'aggs': {'hidden': {'filters': {'filters': named}}},
        },
    )
    buckets = ((resp.get('aggregations') or {}).get('hidden') or {}).get('buckets') or {}
    for key in named:
        counts[key] = int((buckets.get(key) or {}).get('doc_count', 0))
    return counts


async def hidden_in_record(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    *,
    include_test: bool,
    include_excluded: bool,
) -> HiddenResult:
    """The items matching ``f`` that the list hides, read from the record: a summary sum when ``f``
    is summary keys, else a count capped at ``TOTAL_CAP`` (``capped`` says a count is a lower
    bound). A kind the page includes counts 0."""
    return await hidden_counts_rows(
        session, project_id, f, scope, include_test=include_test, include_excluded=include_excluded
    )
