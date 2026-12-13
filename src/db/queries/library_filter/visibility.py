"""The visibility family: which list a photo shows in, and its favourite and pick flags.

The list rule is the one of :mod:`src.domain.library_visibility` (locked beats trashed beats hidden beats
archived beats shown; a locked photo is hidden too, so every list that leaves hidden photos out leaves it out,
and the Hidden and Trash lists name ``NOT s.locked``), written so each list's partial index applies: ``favourite`` implies the
predicate of ``ix_photo_state_favourite``, ``hidden`` or ``archived`` that of
``ix_photo_state_hidden_archived``, ``trashed_at IS NOT NULL`` that of ``ix_photo_state_trashed``
(a partial index is used when the query's WHERE implies its predicate,
https://www.postgresql.org/docs/18/indexes-partial.html). The flag columns are ``NOT NULL``, so every
condition is null-free.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.library_rules_schema import RuleFieldSpecRow
from src.domain.library_visibility import ARCHIVED, HIDDEN, LOCKED, SHOWN, TRASHED


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec, Visibility

FIELDS = frozenset({'favourite', 'pick', 'visibility'})
PICKS = ('pick', 'reject', 'none')
RULE_FIELDS = (
    RuleFieldSpecRow('favourite', 'Favourite', 'bool', ('is',)),
    RuleFieldSpecRow('archived', 'Archived', 'bool', ('is',)),
    RuleFieldSpecRow('pick', 'Pick', 'string_list', ('in',), choices=PICKS),
)

_NOT_TRASHED = 's.trashed_at IS NULL'
_LISTS: dict[str, str] = {
    'default': f'{_NOT_TRASHED} AND NOT s.hidden AND NOT s.archived',
    'favourites': f's.favourite AND {_NOT_TRASHED} AND NOT s.hidden',
    'archived': f's.archived AND {_NOT_TRASHED} AND NOT s.hidden',
    'hidden': f's.hidden AND NOT s.locked AND {_NOT_TRASHED}',
    'trash': 's.trashed_at IS NOT NULL AND NOT s.locked',
    # the locked folder (``ix_photo_state_locked``): never named by the wire's list choice, only by the
    # locked list's own route, which opens it for an elevated session
    'locked': f's.locked AND {_NOT_TRASHED}',
    # every photo outside the locked folder, whatever else it is (shown, archived, hidden or trashed): the list of
    # the photos one operation touched, which may have trashed or hidden them. Named by that route only, never by the
    # wire's list choice; the locked folder stays out of it, as out of every list but its own.
    'unlocked': 'NOT s.locked',
}
# The ``vis`` values of ``sum_timeline`` each list counts; ``favourites`` is not a summary key.
_SUMMARY_VIS: dict[str, tuple[int, ...]] = {
    'default': (SHOWN,),
    'archived': (ARCHIVED,),
    'hidden': (HIDDEN,),
    'trash': (TRASHED,),
    'locked': (LOCKED,),
}


def visibility_clause(visibility: Visibility) -> str:
    """The photos of one list over ``photo_state s`` (binds nothing)."""
    return _LISTS[visibility]


def summary_vis(visibility: Visibility) -> tuple[int, ...] | None:
    """The ``sum_timeline.vis`` values that count the list ``visibility``, or ``None`` when the
    summary cannot (``favourites``)."""
    return _SUMMARY_VIS.get(visibility)


def _picks(value: Any) -> list[str]:
    if not isinstance(value, list) or not value or any(v not in PICKS for v in value):
        msg = f'pick: give a list of {", ".join(PICKS)}'
        raise ValueError(msg)
    return sorted(set(value))


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    del scope
    if field in ('favourite', 'archived') and op == 'is':
        if not isinstance(value, bool):
            msg = f'{field}: give true or false'
            raise ValueError(msg)
        return f's.{field}' if value else f'NOT s.{field}'
    if field == 'pick' and op == 'in':
        return f's.pick = ANY({b.bind(_picks(value), cast="text[]")})'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``favourite`` and ``pick`` of ``f`` (the list itself is :func:`visibility_clause`, which the
    builder applies first)."""
    out: list[str] = []
    if f.favourite is not None:
        out.append(condition('favourite', 'is', f.favourite, scope, b))
    if f.pick is not None:
        out.append(condition('pick', 'in', [f.pick], scope, b))
    return out
