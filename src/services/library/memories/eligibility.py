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

A share has a third rule (:func:`shared_where`, read through :func:`shared_eligibility`): what
a person's rule keeps, without the capture-time test (an undated photo is still a photo of an album a
person shared). It is derived from the same ``shown`` list, so a conjunct added to ``shown`` later reaches a
share too; a share reads neither the meanings, the culling profile nor the stacks, so an unreadable culling
profile stops a memory and no share. The rule has two forms: :func:`media_where` for the surfaces that serve
videos (the share lists, a share's pictures and its video routes) and :func:`shared_where`, the same with one more
conjunct, that it is a photo, for the ones that still serve photos only (uploads, copies, the phone's shared
albums, the share zip, the digest of new photos).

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
from src.services.library.graph.exclusion import persons_of
from src.services.library.meanings.status import meanings_on


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope

PREFIX = 'xe'
DATED = 's.taken_local IS NOT NULL'
"""The capture-time conjunct of ``shown``: a memory needs a date, a share does not."""
PHOTO_ONLY = "s.media_kind = 'photo'"
"""The conjunct that keeps a share surface to photos: a video is a ``photos`` row, and only the surfaces that serve
videos leave it out (:func:`media_where`)."""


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
    excluded_persons: frozenset[int] = frozenset()
    """The persons a ``block`` or ``hide`` rule keeps out as the rules stand now: a memory about one of them, or about
    a group with one among its members, is neither made, listed nor picked (the knowledge graph's rule 3)."""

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


def media_where(shown: tuple[str, ...]) -> tuple[str, ...]:
    """The share rule of a ``shown`` list for a surface that serves photos and videos."""
    return tuple(c for c in shown if c != DATED)


def shared_where(shown: tuple[str, ...]) -> tuple[str, ...]:
    """The share rule of a ``shown`` list for a surface that serves photos only (the one place it is derived)."""
    return (*media_where(shown), PHOTO_ONLY)


@dataclass(frozen=True)
class SharedEligibility:
    """What a share reads of the library's rules: the conjuncts over ``photo_state s`` and their values."""

    where_shared: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def where_media(self) -> tuple[str, ...]:
        """The same rule without the photo-only conjunct: what a surface that serves videos reads."""
        return tuple(c for c in self.where_shared if c != PHOTO_ONLY)


@dataclass(frozen=True)
class Shown:
    """The library's rules as they stand now, and the ``shown`` conjuncts built from them."""

    scope: LibraryScope
    binder: Binder
    clauses: tuple[str, ...]
    visible: str
    """The shown-list conjunct (not trashed, hidden or archived)."""
    processed: str
    """The conjunct that the photo's faces are detected and grouped."""
    kept: str
    """The exclusion rules' conjuncts of ``created_clauses`` joined, ``TRUE`` when none applies."""

    @property
    def shared(self) -> str:
        """The share rule of these clauses for photos and videos as one test (what a share list reads)."""
        return _all(media_where(self.clauses))


async def shown_clauses(session: AsyncSession, project: uuid.UUID) -> Shown:
    """Read the library's rules and build the ``shown`` conjuncts: the one function :func:`eligibility`
    and :func:`shared_eligibility` both start from."""
    async with project_tx(session, project):
        scope = await query.library_scope(session, project, positions=False)
    b = Binder(prefix=PREFIX)
    visible = visibility_clause('default')
    processed = f'NOT ({ExclusionSql(scope, b).unprocessed()})'
    kept = tuple(created_clauses(rules_of(scope), ExclusionSql(scope, b)))
    return Shown(scope, b, (visible, DATED, processed, *kept), visible, processed, _all(kept))


async def shared_eligibility(session: AsyncSession, project: uuid.UUID) -> SharedEligibility:
    """The share rule of the library as its rules stand now (a rule added a second ago is in it).

    Opens its own transaction: call it with a session that is not inside ``project_tx``. The culling
    profile is not read, so an unreadable one does not stop a share.
    """
    shown = await shown_clauses(session, project)
    return SharedEligibility(shared_where(shown.clauses), dict(shown.binder.params))


async def eligibility(session: AsyncSession, project: uuid.UUID) -> Eligibility:
    """The eligibility of the library's photos as its rules stand now.

    Raises:
        EligibilityError: the culling profile's blur limit cannot be read (a stored profile that no
            longer fits its model): no photo is then known to be sharp enough.
    """
    on = await meanings_on(session, project)
    shown = await shown_clauses(session, project)
    scope, b = shown.scope, shown.binder
    if scope.blur_max is None:
        msg = 'the stored culling profile cannot be read, so no photo is eligible'
        raise EligibilityError(msg)
    where = [
        *shown.clauses,
        *utility_clause(on),
        quality.condition('quality', 'is', 'ok', scope, b),
        stacks.condition('collapse_stacks', 'is', True, scope, b),
    ]
    weight = show_less_weight(rules_of(scope), ExclusionSql(scope, b))
    return Eligibility(
        tuple(where),
        dict(b.params),
        weight,
        shown.clauses,
        tuple(utility_clause(on)),
        persons_of(scope),
    )
