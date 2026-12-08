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
    wanted = set(f.embedding_state)
    if wanted == {EMBEDDED}:
        return [f'EXISTS (SELECT 1 FROM {table} v WHERE v.subject_key = s.item_key)']  # nosec B608 - table checked by checked_table
    # Several states are an OR. PostgreSQL turns an EXISTS under an OR into a hashed subplan that reads
    # the whole vector table (or the space's whole gap list) once per query; a correlated scalar
    # subquery cannot be hashed, so each candidate row probes the table's primary key instead.
    has = f'(SELECT 1 FROM {table} v WHERE v.subject_key = s.item_key)'  # nosec B608 - table checked by checked_table
    space = b.bind(scope.item_space_id, cast='uuid')

    def gap(reason: str | None = None) -> str:
        wanted_reason = '' if reason is None else f" AND g.reason = '{reason}'"  # a module constant
        return f'(SELECT 1 FROM vector_gaps g WHERE g.space_id = {space} AND g.subject_key = s.item_key{wanted_reason})'  # nosec B608 - the space id is a bound parameter, no input in the text

    branches = {
        EMBEDDED: f'{has} IS NOT NULL',
        DEFERRED: f'({has} IS NULL AND {gap()} IS NULL)',
        NOT_SELECTED: f'({has} IS NULL AND {gap(NOT_SELECTED)} IS NOT NULL)',
        FAILED: f'({has} IS NULL AND {gap(FAILED)} IS NOT NULL)',
    }
    return ['(' + ' OR '.join(branches[s] for s in _STATES if s in wanted) + ')']
