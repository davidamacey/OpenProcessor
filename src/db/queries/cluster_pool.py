"""The pool a clustering run, the residual scorers and the projection fit: one named predicate over ``item_state s``.

The pool is the items nobody has settled: not validated by a person, not set aside, and not carrying a
class a classifier or a person is confident of (``class_source`` is none of
:func:`~src.domain.ingest_class_sources.confident_class_sources`). An item whose review was dismissed
is still in the pool: dismissing hides it from the review queue, it does not settle its class. An item
with no ``class_source`` is in the pool (``NOT (NULL = ANY(...))`` would drop it, so the test is
written out). Training-adjacent callers also keep the frozen test holdout out.

The result is the ``where`` of :func:`src.db.repos.vector_stream.stream_item_vectors` and its bound
values; nothing is written into the text.
"""

from __future__ import annotations

from src.db.queries.item_filter.registry import FilterSql
from src.domain.ingest_class_sources import confident_class_sources


def residual_pool_where(*, exclude_holdout: bool) -> FilterSql:
    """The conjuncts of the pool over ``item_state s`` and their bound values."""
    parts = [
        'NOT s.class_validated',
        'NOT s.excluded',
        '(s.class_source IS NULL OR NOT (s.class_source = ANY(CAST(:pool_confident AS text[]))))',
    ]
    if exclude_holdout:
        parts.append('NOT s.holdout')
    return FilterSql(' AND '.join(parts), {'pool_confident': sorted(confident_class_sources())})
