"""What a phone may see: the one rule every feed line and every phone media read applies.

A photo is in a phone's view when its visibility (:data:`~src.domain.library_visibility.VISIBILITY_SQL`) is
``SHOWN`` or ``ARCHIVED`` (a trashed or hidden photo is out, and so is chapter 13's locked one, which is
also hidden) and no view clause of the library's enabled hide-level rules leaves it out
(:func:`~src.domain.library_visibility.view_clauses`, through
:func:`~src.services.library.exclusion_filters.view_filter_of`, which fails closed on unprocessed
photos while a person rule hides). Nothing here decides a rule: the clauses are the library's own, so a
phone and the timeline cannot disagree about a hidden photo (chapter 16 INTERFACE section 6).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.queries.library_filter.exclusions import subset_sql
from src.domain.library_visibility import ARCHIVED, SHOWN, VISIBILITY_SQL
from src.services.library.exclusion_filters import view_filter_of


if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope

PHONE_VIEW_PREFIX: Final = 'pv'
"""The bind prefix of the view conjuncts, apart from the names a phone statement binds."""
IN_VIEW: Final = f'{VISIBILITY_SQL} IN ({SHOWN}, {ARCHIVED})'
"""Shown or archived, over the columns of ``photo_state s``."""


def phone_where(scope: FilterScope) -> tuple[list[str], dict[str, Any]]:
    """The conjuncts over ``photo_state s`` that keep a photo in a phone's view, with their bound
    values: the visibility test, then the library's view clauses (none while no hide-level rule is
    enabled)."""
    view = view_filter_of(scope, prefix=PHONE_VIEW_PREFIX)
    return [IN_VIEW, *view.where], dict(view.params)


async def phone_view_keys(
    session: AsyncSession, scope: FilterScope, photo_keys: Iterable[int]
) -> set[int]:
    """The keys of ``photo_keys`` a phone may see, read in one statement by the primary key of
    ``photo_state`` (a key of another library or with no row is left out). The session is inside the
    library's ``project_tx``; ``scope`` is the library's (``query.library_scope``)."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return set()
    where, params = phone_where(scope)
    found = await session.execute(text(subset_sql(where)), {**params, 'keys': wanted})
    return {int(k) for k in found.scalars()}


__all__ = ['IN_VIEW', 'PHONE_VIEW_PREFIX', 'phone_view_keys', 'phone_where']
