"""The exclusion rules as the other surfaces of a library apply them, beside ``query.build()``.

``query.build()`` applies the view clauses to every list it composes. A surface that reads photos
with its own statement (a cover, a member or person count, a person's faces, a map box, a track's
photos, keyword counts, the suggestions, the Duplicates page, the metadata report) takes
:func:`view_filter`: the same conjuncts over ``photo_state s`` with their bound values, empty while
no hide-level rule is enabled, so a statement with no rule is the one it was. Created outputs and
send to project take :func:`created_photo_keys` (block and hide, failing closed on photos not yet
checked for faces while any person rule exists). Every read is inside the caller's ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import ExclusionSql, rules_of, subset_sql
from src.domain.library_visibility import (
    PERSON_RULE,
    VIEW_LEVELS,
    created_clauses,
    has_view,
    view_clauses,
)
from src.services.library import query


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope

VIEW_PREFIX = 'xv'
"""The bind prefix of the view conjuncts, apart from the names a surface's own statement binds."""


@dataclass(frozen=True)
class ViewFilter:
    """The view conjuncts of a library's enabled hide-level rules over ``photo_state s``, with their
    bound values (none while no such rule is enabled), and the live persons those rules name."""

    where: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    hidden_persons: frozenset[int] = frozenset()

    @property
    def applies(self) -> bool:
        """Whether a rule leaves photos out: then a count shown to the person is the grouped count
        over the filtered photos."""
        return bool(self.where)


def view_filter_of(scope: FilterScope, prefix: str = VIEW_PREFIX) -> ViewFilter:
    """The :class:`ViewFilter` of a scope ``library_scope()`` read."""
    rules = rules_of(scope)
    if not has_view(rules):
        return ViewFilter()
    b = Binder(prefix=prefix)
    where = tuple(view_clauses(rules, ExclusionSql(scope, b)))
    persons = frozenset(
        r.person_key
        for r in rules
        if r.subject_kind == PERSON_RULE and r.level in VIEW_LEVELS and r.person_key is not None
    )
    return ViewFilter(where, b.params, persons)


async def view_filter(session: AsyncSession, project: uuid.UUID) -> ViewFilter:
    """The :class:`ViewFilter` of the library's enabled rules, read once."""
    return view_filter_of(await query.library_scope(session, project, positions=False))


async def hidden_person_keys(session: AsyncSession, project: uuid.UUID) -> frozenset[int]:
    """The live persons an enabled hide-level rule names: the people list and the suggestions leave
    them out."""
    return (await view_filter(session, project)).hidden_persons


async def _kept(
    session: AsyncSession, photo_keys: Sequence[int], where: Sequence[str], params: dict[str, Any]
) -> list[int]:
    if not where or not photo_keys:
        return list(photo_keys)
    found = await session.execute(
        text(subset_sql(where)), {**params, 'keys': sorted(set(photo_keys))}
    )
    kept = {int(k) for k in found.scalars()}
    return [k for k in photo_keys if k in kept]


async def keys_kept_by(
    session: AsyncSession, view: ViewFilter, photo_keys: Sequence[int]
) -> list[int]:
    """The keys of ``photo_keys`` ``view`` keeps, in the given order, in one set read (all of them
    while no hide-level rule is enabled)."""
    return await _kept(session, photo_keys, view.where, view.params)


async def visible_photo_keys(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """The keys of ``photo_keys`` the view clauses keep, in the given order, in one set read (all of
    them while no hide-level rule is enabled)."""
    return await keys_kept_by(session, await view_filter(session, project), photo_keys)


async def created_photo_keys(
    session: AsyncSession, scope: FilterScope, photo_keys: Sequence[int]
) -> list[int]:
    """The keys of ``photo_keys`` the created clauses keep (eligible for a created output and for
    send to project), in the given order, in one set read."""
    b = Binder(prefix='xc')
    where = created_clauses(rules_of(scope), ExclusionSql(scope, b))
    return await _kept(session, photo_keys, where, b.params)


__all__ = [
    'VIEW_PREFIX',
    'ViewFilter',
    'created_photo_keys',
    'hidden_person_keys',
    'keys_kept_by',
    'view_filter',
    'view_filter_of',
    'visible_photo_keys',
]
