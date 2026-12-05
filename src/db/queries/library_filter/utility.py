"""The utility family: a photo that is a screenshot, a document or a receipt, by what the picture is or
by what its file says.

Chapter 5's utility meanings (``meaning_details.meaning_kind = 'utility'``, active) hold such photos as
members; the meaning test is the probe the created-output rule negates (``UTILITY_MEMBER_SQL``: the photo's
rows of ``ix_membership_state_subject``, each looked up in ``meaning_details`` by its key). The metadata
test is the photo's own ``photo_state.utility_by_metadata`` (the screenshot and scan rules the
``photo_state`` writer applies, ``utility_flag.py``). Either one holds: TRUE or FALSE, never NULL (the
column is ``NOT NULL``). A rule field only: no flat filter field. Where meanings are off only the metadata
test can match.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.meanings import KEEP_OUT_SQL, UTILITY_MEMBER_SQL
from src.domain.library_rules_schema import RuleFieldSpecRow


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS: frozenset[str] = frozenset()
RULE_FIELDS = (RuleFieldSpecRow('utility', 'Screenshot, document or receipt', 'bool', ('is',)),)
UTILITY_ANY_SQL = f'({UTILITY_MEMBER_SQL} OR s.utility_by_metadata)'
"""A utility photo by its meaning or by its file's metadata."""
UTILITY_EVIDENCE_SQL = f'({UTILITY_ANY_SQL} OR NOT ({KEEP_OUT_SQL}))'
"""A utility photo by any evidence the created-output rule keeps it out on: its meaning, its file's metadata, or a
score in a utility meaning's keep-out band (what an event's share of screenshots, documents and receipts counts)."""


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    del scope, b
    if field == 'utility' and op == 'is':
        if not isinstance(value, bool):
            msg = 'utility: give true or false'
            raise ValueError(msg)
        return UTILITY_ANY_SQL if value else f'NOT {UTILITY_ANY_SQL}'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """No flat filter field of this family."""
    del f, scope, b
    return []
