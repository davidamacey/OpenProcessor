"""The stacks family: a list that shows each stack of near-copies once.

A stack is a group of purpose ``dedup`` of the current near-duplicate run at the image level
(``LibraryScope.stack_run_id``, read once per request). A collapsed list keeps a photo that is in no
group of that run, or that is the top of its group: the photo a person picked (its
``photo_state.stack_pick_group`` is the group's lineage id), else the automatic top the ranking
stored after the run (``near_dup_groups.auto_top_key``), else the group's representative while the
run is not ranked yet. A pick whose photo has left the group no longer counts. When the top itself is
not in the default list (trashed, hidden or archived) the stack falls apart into its members that are,
until the next ranking: a photo is never lost from the timeline by collapsing.

Every probe is by an index: the member row by ``(run_id, purpose, member_id)``, its group by
``near_dup_groups`` primary key, the group's members by ``ix_near_dup_members_group`` joined to
``photo_state`` by its primary key (the person's pick), and the top's own ``photo_state`` row by its
primary key. The application reads under row-level security, where a qual that is not leakproof runs
only after the policy's and cannot be an index condition below it
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html, ``LEAKPROOF`` in
https://www.postgresql.org/docs/18/sql-createfunction.html). The planner holds a ``COALESCE`` to be
leaky, so the top is never probed as ``photo_key = COALESCE(pick, auto top, representative)`` (that
was a sequential scan of ``photo_state`` for each stacked photo): a ``CASE`` picks the branch, and
each branch probes by a plain column (``photo_key = g.auto_top_key``). The tests are TRUE or FALSE,
never NULL (``hidden`` and ``archived`` are ``NOT NULL``). The family serves no rule field: collapsing
is a way to show a list, not something a smart album keeps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'collapse_stacks'})
RULE_FIELDS = ()


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """The test of a collapsed list: the photo is in no stack, or is the top of its stack. A scope with
    no current run has no stack, so every photo passes."""
    if field != 'collapse_stacks' or op != 'is' or value is not True:
        msg = f'{field}: the operator {op!r} is not served'
        raise ValueError(msg)
    run = scope.stack_run_id if isinstance(scope, LibraryScope) else None
    if run is None:
        return 'TRUE'
    bound = b.bind(run, cast='uuid')
    return (
        '(NOT EXISTS (SELECT 1 FROM near_dup_members nm '  # nosec B608  constant fragments; values are bound
        f"WHERE nm.run_id = {bound} AND nm.purpose = 'dedup' AND nm.member_id = s.photo_key) "
        'OR EXISTS (SELECT 1 FROM near_dup_members nm JOIN near_dup_groups g ON g.id = nm.group_id '
        'LEFT JOIN LATERAL (SELECT pm.member_id AS top_key, '
        f'({_shown("ps")}) AS shown FROM near_dup_members pm '
        'JOIN photo_state ps ON ps.photo_key = pm.member_id '
        'WHERE pm.group_id = g.id AND ps.stack_pick_group = g.lineage_id '
        'ORDER BY pm.member_id LIMIT 1) pick ON TRUE '
        f"WHERE nm.run_id = {bound} AND nm.purpose = 'dedup' AND nm.member_id = s.photo_key "
        'AND CASE WHEN pick.top_key IS NOT NULL THEN (s.photo_key = pick.top_key OR NOT pick.shown) '
        f'WHEN g.auto_top_key IS NOT NULL THEN {_top_or_gone("g.auto_top_key")} '
        f'ELSE {_top_or_gone("g.representative_id")} END))'
    )


def _shown(alias: str) -> str:
    """The ``photo_state`` row ``alias`` is in the default list."""
    return f'{alias}.trashed_at IS NULL AND NOT {alias}.hidden AND NOT {alias}.archived'


def _top_or_gone(top: str) -> str:
    """The photo is the top ``top`` (a column of the group), or that top is not in the default list;
    the probe is ``photo_key = <column>``, a leakproof equality the planner serves by the primary
    key under row-level security."""
    return (
        f'(s.photo_key = {top} OR NOT EXISTS (SELECT 1 FROM photo_state ts '  # nosec B608  constant fragments
        f'WHERE ts.photo_key = {top} AND {_shown("ts")}))'
    )


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``collapse_stacks`` of ``f``: only ``True`` collapses; ``False`` and left out show every photo."""
    if f.collapse_stacks is not True:
        return []
    test = condition('collapse_stacks', 'is', True, scope, b)
    return [] if test == 'TRUE' else [test]
