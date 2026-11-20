"""A selection of items to act on: explicit ids or a filter, optionally capped.

The "run on selection" routes (embed, label, cluster, export, reprocess) take
an :class:`ItemSelection`. The caller either names crop ids or sends the same
:class:`~src.domain.item_filter.ItemFilter` the list routes accept,
plus an optional cap: the ``limit`` largest boxes, or a ``limit``-sized random
sample (deterministic for a given ``seed``). A filter selection is resolved
here, once, so the action runs on exactly the ids a dry run counted.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.db.queries.item_filter import (
    FilterNotMovedError,
    FilterSql,
    item_filter_sql,
    refuse_pending,
    visibility_clauses,
)
from src.db.queries.totals import count_items
from src.db.repos.item_reads import resolve_scope
from src.db.repos.selection_reads import Sample, ids_where, parse_crop_ids, selection_crop_ids
from src.db.session import project_tx
from src.domain.item_filter import MAX_SELECTION_IDS, ItemFilter


if TYPE_CHECKING:
    import uuid

    from opensearchpy import AsyncOpenSearch
    from sqlalchemy.ext.asyncio import AsyncSession


MAX_BULK_SELECTION = 20_000
"""A filter selection above this is refused, not truncated: add a limit or a tighter filter.
Also the most items one label operation can have written."""
# A filter that matches more than this cannot be capped or sampled here: narrow it.
MAX_SELECTION_SCAN = 500_000
SCAN_BUDGET_MS = 2000
_PAGE = 5000


class SelectionError(ValueError):
    """The selection is malformed or too large to resolve (a 4xx, never a silent truncation)."""


class ItemSelection(BaseModel):
    """Exactly one of ``crop_ids`` / ``filter``; ``limit`` / ``sample`` apply to a filter."""

    model_config = ConfigDict(extra='forbid')

    crop_ids: list[str] | None = Field(default=None, max_length=MAX_SELECTION_IDS)
    filter: ItemFilter | None = None
    limit: int | None = Field(default=None, ge=1)
    sample: Sample | None = None
    seed: int = 0
    # A filter selection includes hold-out and human-ignored items only when asked.
    include_test: bool = False
    include_excluded: bool = False

    @model_validator(mode='after')
    def _one_form(self) -> Self:
        if (self.crop_ids is None) == (self.filter is None):
            msg = 'exactly one of crop_ids or filter is required'
            raise ValueError(msg)
        if self.crop_ids is not None and (self.limit is not None or self.sample is not None):
            msg = 'limit and sample apply to a filter selection, not to explicit crop_ids'
            raise ValueError(msg)
        if self.sample is not None and self.limit is None:
            msg = 'sample needs a limit'
            raise ValueError(msg)
        if self.filter is not None and self.filter.is_empty() and self.limit is None:
            msg = 'an empty filter selects every item; set a filter field or a limit'
            raise ValueError(msg)
        return self


async def _scan(
    opensearch: AsyncOpenSearch, query: dict[str, Any], index: str
) -> list[tuple[str, float]]:
    """``(crop_id, area)`` of every match, ``crop_id`` order, bounded."""
    out: list[tuple[str, float]] = []
    cursor: list[Any] | None = None
    while True:
        body: dict[str, Any] = {
            'size': _PAGE,
            '_source': ['crop_area_norm'],
            'query': query,
            'sort': [{'crop_id': 'asc'}],
        }
        if cursor is not None:
            body['search_after'] = cursor
        hits = ((await opensearch.search(index=index, body=body)).get('hits') or {}).get(
            'hits'
        ) or []
        if not hits:
            break
        out.extend(
            (h['_id'], float((h.get('_source') or {}).get('crop_area_norm') or 0.0)) for h in hits
        )
        if len(out) > MAX_SELECTION_SCAN:
            msg = f'the filter matches more than {MAX_SELECTION_SCAN} items; narrow it'
            raise SelectionError(msg)
        cursor = hits[-1].get('sort')
        if cursor is None or len(hits) < _PAGE:
            break
    return out


async def resolve_ids(
    opensearch: AsyncOpenSearch,
    query: dict[str, Any],
    *,
    index: str,
    limit: int | None = None,
    sample: Sample | None = None,
    seed: int = 0,
) -> list[str]:
    """The ids ``query`` matches, capped by ``limit`` (``largest`` boxes, a
    seeded ``random`` draw, else the first in ``crop_id`` order). A draw is
    returned sorted; ``largest`` keeps its largest-first order."""
    found = await _scan(opensearch, query, index)
    if limit is not None and len(found) > limit:
        if sample == 'random':
            found = sorted(random.Random(seed).sample(found, limit))
        elif sample == 'largest':
            found = sorted(found, key=lambda r: (-r[1], r[0]))[:limit]
        else:
            found = found[:limit]
    return [crop_id for crop_id, _ in found]


async def selection_where(
    session: AsyncSession, project_id: uuid.UUID, sel: ItemSelection
) -> FilterSql:
    """The selection as SQL over ``item_state s`` (call inside ``project_tx``). Explicit ids name
    the items asked for; a filter leaves out hold-out and human-ignored items unless asked.

    Raises:
        ValueError: a malformed band or id.
        FilterNotMovedError: the filter reads a family that has not moved.
    """
    if sel.crop_ids is not None:
        return ids_where(parse_crop_ids(sel.crop_ids))
    assert sel.filter is not None
    refuse_pending(sel.filter)
    extra = visibility_clauses(
        include_test=sel.include_test,
        include_excluded=sel.include_excluded or 'excluded' in sel.filter.review_status,
    )
    scope = await resolve_scope(session, project_id, sel.filter)
    return item_filter_sql(sel.filter, scope, extra=extra)


async def resolve_selection(
    session: AsyncSession, project_id: uuid.UUID, sel: ItemSelection
) -> list[str]:
    """The crop ids the selection names (explicit ids keep the caller's order, deduplicated; a
    filter is read from the record in ``crop_id`` order, or capped by ``limit`` / ``sample``).
    Without a ``limit`` a selection above ``MAX_BULK_SELECTION`` is refused, never truncated.

    Raises:
        SelectionError: a malformed filter, a family that has not moved, or a filter that
            matches more than ``MAX_SELECTION_SCAN`` items (a ``limit`` set) or ``MAX_BULK_SELECTION``.
    """
    if sel.crop_ids is not None:
        return list(dict.fromkeys(sel.crop_ids))
    try:
        async with project_tx(session, project_id):
            where = await selection_where(session, project_id, sel)
            scanned = MAX_SELECTION_SCAN if sel.limit is not None else MAX_BULK_SELECTION
            total = await count_items(
                session, project_id, where, cap=scanned, budget_ms=SCAN_BUDGET_MS
            )
            if total.capped or total.unknown:
                msg = (
                    f'the filter matches more than {scanned} items; narrow it'
                    if sel.limit is not None
                    else f'the selection names more than {MAX_BULK_SELECTION} items; '
                    f'the limit is {MAX_BULK_SELECTION} (set limit)'
                )
                raise SelectionError(msg)
            return await selection_crop_ids(
                session,
                project_id,
                where,
                limit=sel.limit if sel.limit is not None else MAX_BULK_SELECTION,
                sample=sel.sample,
                seed=sel.seed,
            )
    except SelectionError:
        raise
    except (ValueError, FilterNotMovedError) as exc:
        raise SelectionError(str(exc)) from exc


__all__ = [
    'MAX_BULK_SELECTION',
    'MAX_SELECTION_SCAN',
    'SCAN_BUDGET_MS',
    'ItemSelection',
    'SelectionError',
    'resolve_ids',
    'resolve_selection',
    'selection_where',
]
