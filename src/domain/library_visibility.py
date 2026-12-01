"""Which list a photo shows in: the one rule behind the timeline counts and the list filters, and
which exclusion rule keeps a photo out of which surface.

A photo is shown, archived, hidden, trashed or locked; locked beats trashed beats hidden beats archived
beats shown (a locked photo is hidden too, and a photo cannot be trashed while it is locked). The
writer of the month counts (kind 11 of ``sum_deltas``) and lane L-A3's query builder both use this module,
so a count and the list it opens cannot disagree.

An exclusion rule (``exclusion_rules``) has a level: ``hide`` takes its photos out of every view,
``block`` and ``hide`` out of every created output (memories, featured photos, slideshows, renders,
send to project), and ``show_less`` only lowers a photo's weight there (20_p2b_curate.md section 2.1).
:func:`view_clauses` and :func:`created_clauses` are the two clause sets; the SQL of each rule's test
comes from the caller (:class:`RuleSql`, written by ``src.db.queries.library_filter.exclusions``), so
this module only decides which rules reach a surface and how their tests combine. While a person rule
exists, a photo whose faces are not yet processed fails closed (INTERFACE section 7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Protocol


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Mapping, Sequence

SHOWN, ARCHIVED, HIDDEN, TRASHED, LOCKED = 0, 1, 2, 3, 4

# The same rule over ``photo_state`` columns (locked, trashed_at, hidden, archived), for a statement that
# counts or filters by visibility.
VISIBILITY_SQL = (
    f'(CASE WHEN locked THEN {LOCKED} WHEN trashed_at IS NOT NULL THEN {TRASHED} '
    f'WHEN hidden THEN {HIDDEN} WHEN archived THEN {ARCHIVED} ELSE {SHOWN} END)'
)


def visibility(
    trashed_at: dt.datetime | None, hidden: bool, archived: bool, *, locked: bool = False
) -> int:
    """The visibility of one photo: 4 locked, 3 trashed, 2 hidden, 1 archived, 0 shown."""
    if locked:
        return LOCKED
    if trashed_at is not None:
        return TRASHED
    if hidden:
        return HIDDEN
    if archived:
        return ARCHIVED
    return SHOWN


VIEW_LEVELS: Final = frozenset({'hide'})
"""The levels that take a photo out of the views (the timeline and every browsing list)."""
CREATED_LEVELS: Final = frozenset({'block', 'hide'})
"""The levels that take a photo out of created outputs and out of send to project."""
SHOW_LESS: Final = 'show_less'
SHOW_LESS_WEIGHT: Final = 0.2
"""The weight of a photo a show-less rule covers, as a memory's cover or key photo."""
PERSON_RULE: Final = 'person'
PLACE_RULE: Final = 'place'


@dataclass(frozen=True)
class ActiveRule:
    """An enabled rule as one request reads it: its stored subject, and for a person rule the live
    end of the person's merge chain (``None``: the person is gone), for an album rule the album's wire
    id (``None``: the album is gone). ``rule_key`` is ``None`` for an unsaved rule (a preview), which
    has no decisions and no candidates."""

    rule_key: int | None
    subject_kind: str
    level: str
    subject: Mapping[str, Any] = field(default_factory=dict)
    person_key: int | None = None
    album_id: str | None = None


class RuleSql(Protocol):
    """The SQL of the tests a clause set combines, over the photo row of the statement."""

    def excluded(self, rules: Sequence[ActiveRule]) -> str:
        """TRUE when any of ``rules`` covers the photo: each rule's predicate, overridden both ways by
        a person's forced or released decision on that rule; never NULL. The decisions of the whole
        set are read in one probe, so the test does not add a probe per rule."""
        ...

    def unprocessed(self) -> str:
        """TRUE when the photo's faces are not yet detected, or detected and not yet grouped."""
        ...


def has_view(rules: Iterable[ActiveRule]) -> bool:
    """Whether any rule takes photos out of the views: then no summary counts a list, and a count shown
    to the person is the grouped count over the filtered photos."""
    return any(r.level in VIEW_LEVELS for r in rules)


def _left_out(tests: list[str]) -> list[str]:
    return [f'NOT ({" OR ".join(tests)})'] if tests else []


def view_clauses(rules: Iterable[ActiveRule], sql: RuleSql) -> list[str]:
    """The conjuncts that keep the photos of hide-level rules out of a browsing list, failing closed
    on unprocessed photos while a hide-level person rule exists."""
    hiding = [r for r in rules if r.level in VIEW_LEVELS]
    tests = [sql.excluded(hiding)] if hiding else []
    if any(r.subject_kind == PERSON_RULE for r in hiding):
        tests.append(sql.unprocessed())
    return _left_out(tests)


def created_clauses(rules: Iterable[ActiveRule], sql: RuleSql) -> list[str]:
    """The conjuncts that keep the photos of block- and hide-level rules out of a created output and
    out of send to project, failing closed on unprocessed photos while any person rule exists."""
    every = list(rules)
    creating = [r for r in every if r.level in CREATED_LEVELS]
    tests = [sql.excluded(creating)] if creating else []
    if any(r.subject_kind == PERSON_RULE for r in every):
        tests.append(sql.unprocessed())
    return _left_out(tests)


def show_less_test(rules: Iterable[ActiveRule], sql: RuleSql) -> str | None:
    """TRUE for a photo a show-less rule covers (a boolean expression over the photo row), or ``None``
    when no show-less rule exists."""
    lessening = [r for r in rules if r.level == SHOW_LESS]
    return f'({sql.excluded(lessening)})' if lessening else None


def show_less_weight(rules: Iterable[ActiveRule], sql: RuleSql) -> str:
    """A photo's weight as a created output's cover or key photo: :data:`SHOW_LESS_WEIGHT` when a
    show-less rule covers it, else 1.0 (a number expression over the photo row)."""
    test = show_less_test(rules, sql)
    return '1.0' if test is None else f'(CASE WHEN {test} THEN {SHOW_LESS_WEIGHT} ELSE 1.0 END)'


def left_out_by_surface(level: str, n_covered: int | None) -> dict[str, int | None]:
    """A preview's ``by_surface``: of the ``n_covered`` photos a rule of ``level`` covers, how many
    each surface leaves out (``None`` where the rule applies and its count ran over its budget)."""
    created = n_covered if level in CREATED_LEVELS else 0
    return {
        'views': n_covered if level in VIEW_LEVELS else 0,
        'created': created,
        'send_to_project': created,
    }
