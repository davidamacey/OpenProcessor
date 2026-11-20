"""The filter field the item vector tables answer: ``embedding_state`` (15b P1).

``embedded`` is a row in the primary item space's vector table. ``not_selected`` and ``failed`` are
the reasons of a ``vector_gaps`` row of that space, and only while the item has no vector (a later
vector makes the gap stale). ``deferred`` is no vector and no gap: nothing was tried yet. The
table name reaches a statement only through :func:`src.db.vector_names.checked_table`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.vector_names import checked_table
from src.domain.embedding_state import DEFERRED, EMBEDDED, FAILED, NOT_SELECTED


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter

FIELDS: Final = frozenset({'embedding_state'})
_STATES = (EMBEDDED, NOT_SELECTED, DEFERRED, FAILED)


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """One conjunct: the item is in any of the wanted states."""
    if not f.embedding_state:
        return []
    if scope.item_vector_table is None or scope.item_space_id is None:
        msg = 'embedding_state needs the project primary item space, and the scope has none'
        raise ValueError(msg)
    unknown = [s for s in f.embedding_state if s not in _STATES]
    if unknown:
        msg = f'unknown embedding_state {unknown[0]!r}'
        raise ValueError(msg)
    table = checked_table(scope.item_vector_table)
    has = f'EXISTS (SELECT 1 FROM {table} v WHERE v.subject_key = s.item_key)'  # nosec B608 - table checked by checked_table
    wanted = set(f.embedding_state)
    if wanted == {EMBEDDED}:
        return [has]
    gap = (
        'SELECT 1 FROM vector_gaps g '  # nosec B608 - the space id is a bound parameter, no input in the text
        f'WHERE g.space_id = {b.bind(scope.item_space_id, cast="uuid")} AND g.subject_key = s.item_key'
    )
    branches = {
        EMBEDDED: has,
        DEFERRED: f'(NOT {has} AND NOT EXISTS ({gap}))',
        NOT_SELECTED: f"(NOT {has} AND EXISTS ({gap} AND g.reason = 'not_selected'))",
        FAILED: f"(NOT {has} AND EXISTS ({gap} AND g.reason = 'failed'))",
    }
    return ['(' + ' OR '.join(branches[s] for s in _STATES if s in wanted) + ')']
