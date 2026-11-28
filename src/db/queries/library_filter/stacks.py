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
never NULL (``hidden`` and ``archived`` are ``NOT NULL``). Collapsing is a way to show a list, not
something a smart album keeps, so ``collapse_stacks`` is no rule field.

The rule field ``cleanup`` (the clean-up page's near-copy category, lane L-CU) is the other side of the same
test: the photo is a member of a stack of reason ``near_copy`` whose top is in the default list and is not
that top. A stack of reason ``edited_copy`` is never in it (an edit is never "not the best" of its
original), and a stack whose top has left the default list has no best to keep, so none of its photos is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope
from src.domain.cleanup import MERGED_REASON
from src.domain.library_rules_schema import RuleFieldSpecRow


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'collapse_stacks'})
CLEANUP_FIELD = 'cleanup'
RULE_FIELDS = (
    RuleFieldSpecRow(
        CLEANUP_FIELD, 'A near copy that is not the best of its stack', 'bool', ('is',)
    ),
)


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """The test of a collapsed list (the photo is in no stack, or is the top of its stack), or of the
    rule field ``cleanup`` (the photo is a near copy that is not the best of its stack). A scope with no
    current run has no stack: every photo is collapsed, and none is a near copy."""
    if field == CLEANUP_FIELD and op == 'is':
        if not isinstance(value, bool):
            msg = f'{field}: give true or false'
            raise ValueError(msg)
        test = _spare(scope, b)
        return test if value else f'NOT {test}'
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


def _spare(scope: FilterScope, b: Binder) -> str:
    """The photo is a member of a ``near_copy`` stack whose top (the person's pick, else the stored
    automatic top, else the representative: the branches of the collapsed list) is in the default list
    and is another photo. The probes are the collapsed list's, by the same indexes."""
    run = scope.stack_run_id if isinstance(scope, LibraryScope) else None
    if run is None:
        return '(FALSE)'
    bound = b.bind(run, cast='uuid')
    reason = b.bind(MERGED_REASON)
    return (
        '(EXISTS (SELECT 1 FROM near_dup_members nm JOIN near_dup_groups g ON g.id = nm.group_id '  # nosec B608  constant fragments; values are bound
        'LEFT JOIN LATERAL (SELECT pm.member_id AS top_key, '
        f'({_shown("ps")}) AS shown FROM near_dup_members pm '
        'JOIN photo_state ps ON ps.photo_key = pm.member_id '
        'WHERE pm.group_id = g.id AND ps.stack_pick_group = g.lineage_id '
        'ORDER BY pm.member_id LIMIT 1) pick ON TRUE '
        f"WHERE nm.run_id = {bound} AND nm.purpose = 'dedup' AND nm.member_id = s.photo_key "
        f'AND g.reason = {reason} '
        'AND CASE WHEN pick.top_key IS NOT NULL THEN (pick.shown AND s.photo_key <> pick.top_key) '
        f'WHEN g.auto_top_key IS NOT NULL THEN {_other_top("g.auto_top_key")} '
        f'ELSE {_other_top("g.representative_id")} END))'
    )


def _other_top(top: str) -> str:
    """The top ``top`` (a column of the group) is in the default list and is not the photo."""
    return (
        f'(s.photo_key <> {top} AND EXISTS (SELECT 1 FROM photo_state ts '  # nosec B608  constant fragments
        f'WHERE ts.photo_key = {top} AND {_shown("ts")}))'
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
