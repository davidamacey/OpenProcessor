"""The members of an assist target as the record holds them: which items a filter or a list of crop
ids names, and how many of them the run leaves out (the frozen holdout, the set-aside items).

Every function reads in one short session of the bound project. Ids travel as wire ids (32 hex);
the explicit ids become item keys once (``uq_items_crop_id``: ``item_state`` has no ``crop_id``
index) and every later statement is over the key. The statements are the shared ones: the item
filter's SQL, ``count_items`` and ``selection_crop_ids``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.queries.item_filter import FilterSql, item_filter_sql, refuse_pending
from src.db.queries.totals import count_items
from src.db.repos.item_reads import resolve_scope
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.selection_reads import parse_crop_ids, selection_crop_ids
from src.db.repos.vlm_work import all_of
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_wire
from src.services.curation.item_selection import MAX_SELECTION_SCAN, SCAN_BUDGET_MS


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter

_VISIBLE = FilterSql('NOT s.holdout AND NOT s.excluded', {})
_HOLDOUT = FilterSql('s.holdout', {})
_EXCLUDED = FilterSql('s.excluded AND NOT s.holdout', {})


class TooManyMembersError(ValueError):
    """The target names more items than one run can resolve."""


class CountTimedOutError(RuntimeError):
    """A count the run needs did not finish inside its budget: narrow the target."""


@dataclass(frozen=True)
class Members:
    """The items a target names: the visible ones (not held out, not set aside), in the order the
    caller asked for, and what was left out."""

    ids: list[str]
    holdout: int
    excluded: int
    keys: dict[str, int]
    """Item key of each visible member."""
    not_found: int = 0
    """Explicit ids that name no item."""

    @property
    def named(self) -> int:
        """Items the target names that exist, visible or not."""
        return len(self.ids) + self.holdout + self.excluded


async def _in_project[T](call: Callable[[AsyncSession, uuid.UUID], Awaitable[T]]) -> T:
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return await call(session, project)


async def _count(session: AsyncSession, project: uuid.UUID, where: FilterSql) -> int:
    total = await count_items(
        session, project, where, cap=MAX_SELECTION_SCAN, budget_ms=SCAN_BUDGET_MS
    )
    if total.unknown:
        msg = 'the target is too large to count in time: narrow it'
        raise CountTimedOutError(msg)
    return total.n


async def filter_members(flt: ItemFilter) -> Members:
    """The items ``flt`` matches. Raises ``ValueError`` for a malformed filter or one that reads a
    family that has not moved to the record, and :class:`TooManyMembersError` above
    ``MAX_SELECTION_SCAN`` visible items."""
    refuse_pending(flt)

    async def read(session: AsyncSession, project: uuid.UUID) -> Members:
        where = item_filter_sql(flt, await resolve_scope(session, project, flt))
        holdout = await _count(session, project, all_of(where, _HOLDOUT))
        excluded = await _count(session, project, all_of(where, _EXCLUDED))
        ids = await selection_crop_ids(
            session, project, all_of(where, _VISIBLE), limit=MAX_SELECTION_SCAN + 1
        )
        if len(ids) > MAX_SELECTION_SCAN:
            raise TooManyMembersError(f'the target matches more than {MAX_SELECTION_SCAN} items')
        return Members(ids, holdout, excluded, {})

    return await _in_project(read)


async def crop_members(crop_ids: Sequence[str]) -> Members:
    """The items named by ``crop_ids`` (an id that is not a UUID or names no item counts as not
    found), the visible ones in the caller's order."""
    wanted = [to_wire(u) for u in parse_crop_ids(crop_ids)]

    async def read(session: AsyncSession, project: uuid.UUID) -> Members:
        keys = await item_keys_by_crop_id(session, project, wanted)
        missing = len(set(crop_ids)) - len(keys)
        if not keys:
            return Members([], 0, 0, {}, not_found=missing)
        named = FilterSql('s.item_key = ANY(:sel_keys)', {'sel_keys': sorted(keys.values())})
        holdout = await _count(session, project, all_of(named, _HOLDOUT))
        excluded = await _count(session, project, all_of(named, _EXCLUDED))
        visible = set(
            await selection_crop_ids(session, project, all_of(named, _VISIBLE), limit=len(keys))
        )
        ids = [c for c in wanted if c in visible]
        return Members(ids, holdout, excluded, {c: keys[c] for c in ids}, not_found=missing)

    return await _in_project(read)


__all__ = [
    'CountTimedOutError',
    'Members',
    'TooManyMembersError',
    'crop_members',
    'filter_members',
]
