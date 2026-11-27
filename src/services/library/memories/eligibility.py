"""Which photos a memory may hold: the one eligibility function (INTERFACE sections 7 and 12).

A photo is eligible for a created output when it is shown (not in the trash, hidden or archived), has a
capture time, is processed (its faces detected and grouped), is not covered by a block- or hide-level
exclusion rule (``created_clauses``, failing closed on unprocessed photos while a person rule exists), is
not a utility photo and has been seen by the meanings while they are on (``utility_clause``), is not below
the culling profile's blur limit, and is the top of its stack. :func:`eligibility` reads the rules as they
are now, so a rule added after a build removes the photo on the next read; every statement of the memories
engine takes the :class:`Eligibility` it returns and decides nothing itself.

A photo a person put into a memory by hand (a ``human`` member) passes a second, shorter rule
(:attr:`Eligibility.where_added`): they chose it, so a receipt or a screenshot stays, a blurry photo stays and
a photo under another one of its stack stays; it never passes the trash, a hidden or archived state, a
missing capture time, an unprocessed photo or an exclusion rule. :func:`member_clause` is the one place the
two rules are combined; every read of a memory's members applies it.

``eligibility`` opens its own transactions: call it with a session that is not inside ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import quality, stacks
from src.db.queries.library_filter.exclusions import ExclusionSql, rules_of
from src.db.queries.library_filter.meanings import utility_clause
from src.db.queries.library_filter.visibility import visibility_clause
from src.db.session import project_tx
from src.domain.library_visibility import created_clauses, show_less_weight
from src.services.library import query
from src.services.library.meanings.status import meanings_on


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

PREFIX = 'xe'


class EligibilityError(RuntimeError):
    """The library's rules cannot be read, so nothing is eligible (fail closed)."""


@dataclass(frozen=True)
class Eligibility:
    """The conjuncts over ``photo_state s`` that make a photo eligible, with their bound values."""

    where: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict)
    weight_sql: str = '1.0'
    """A number expression over ``photo_state s``: a photo a show-less rule covers weighs less as a
    memory's cover or key photo (it is still eligible)."""
    where_added: tuple[str, ...] = ()
    """The conjuncts a photo a person added to a memory must pass: the visibility, dated, processed and
    exclusion tests of :attr:`where`, without the utility, quality and stack tests."""
    utility: tuple[str, ...] = ()
    """The conjuncts of :attr:`where` a utility photo fails (what a candidate's served mark is read by)."""

    @property
    def member_where(self) -> tuple[str, ...]:
        """The one conjunct that reads a memory's members (``membership_state m`` joined to
        ``photo_state s``): a machine member passes :attr:`where`, a person's passes :attr:`where_added`."""
        return (member_clause(self),)

    @property
    def added_where(self) -> tuple[str, ...]:
        """The one conjunct that picks the members a person added that still pass :attr:`where_added`."""
        return (added_clause(self),)


def _all(conjuncts: tuple[str, ...]) -> str:
    return ' AND '.join(conjuncts) or 'TRUE'


def member_clause(e: Eligibility, member: str = 'm') -> str:
    """``member`` is the alias of ``membership_state`` (a left join leaves ``source`` null: a photo that is
    no member is read by the machine rule)."""
    return (
        f"(({member}.source IS DISTINCT FROM 'human' AND {_all(e.where)}) "
        f"OR ({member}.source = 'human' AND {_all(e.where_added)}))"
    )


def added_clause(e: Eligibility, member: str = 'm') -> str:
    return f"({member}.source = 'human' AND {_all(e.where_added)})"


async def eligibility(session: AsyncSession, project: uuid.UUID) -> Eligibility:
    """The eligibility of the library's photos as its rules stand now.

    Raises:
        EligibilityError: the culling profile's blur limit cannot be read (a stored profile that no
            longer fits its model): no photo is then known to be sharp enough.
    """
    on = await meanings_on(session, project)
    async with project_tx(session, project):
        scope = await query.library_scope(session, project, positions=False)
        b = Binder(prefix=PREFIX)
        if scope.blur_max is None:
            msg = 'the stored culling profile cannot be read, so no photo is eligible'
            raise EligibilityError(msg)
        shown = [
            visibility_clause('default'),
            's.taken_local IS NOT NULL',
            f'NOT ({ExclusionSql(scope, b).unprocessed()})',
            *created_clauses(rules_of(scope), ExclusionSql(scope, b)),
        ]
        where = [
            *shown,
            *utility_clause(on),
            quality.condition('quality', 'is', 'ok', scope, b),
            stacks.condition('collapse_stacks', 'is', True, scope, b),
        ]
        weight = show_less_weight(rules_of(scope), ExclusionSql(scope, b))
    return Eligibility(
        tuple(where), dict(b.params), weight, tuple(shown), tuple(utility_clause(on))
    )
