"""The utility family: a photo that is a screenshot, a document or a receipt, by what the picture is.

Chapter 5's utility meanings (``meaning_details.meaning_kind = 'utility'``, active) hold such photos as
members; the test is the same probe the created-output rule negates (``UTILITY_MEMBER_SQL``: the photo's
rows of ``ix_membership_state_subject``, each looked up in ``meaning_details`` by its key), TRUE or FALSE,
never NULL. A rule field only: no flat filter field. Where meanings are off the field matches nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.meanings import UTILITY_MEMBER_SQL
from src.domain.library_rules_schema import RuleFieldSpecRow


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS: frozenset[str] = frozenset()
RULE_FIELDS = (RuleFieldSpecRow('utility', 'Screenshot, document or receipt', 'bool', ('is',)),)


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    del scope, b
    if field == 'utility' and op == 'is':
        if not isinstance(value, bool):
            msg = 'utility: give true or false'
            raise ValueError(msg)
        return UTILITY_MEMBER_SQL if value else f'NOT {UTILITY_MEMBER_SQL}'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """No flat filter field of this family."""
    del f, scope, b
    return []
