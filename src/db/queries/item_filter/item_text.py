"""The ``item_text`` family: the items whose crop OCR lines hold every word of the query as the
start of a stored word (15b section 8, "Words").

The words and the keys ``txt.word_items`` named (X25) are resolved before the statement is built,
in :func:`src.db.repos.item_reads.resolve_scope`; this module only binds them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter

FIELDS: Final = frozenset({'item_text'})


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """``item_text``: the item is one the probe named, or, when it named none for the list
    (``item_words_keys`` is ``None``), the item passes ``txt.line_text_has`` by primary key."""
    if f.item_text is None:
        return []
    if scope.item_words is None:
        msg = 'item_text needs its words resolved first (resolve_scope) and the scope has none'
        raise ValueError(msg)
    if scope.item_words_keys is None:
        return [f'txt.line_text_has(s.item_key, {b.bind(list(scope.item_words), cast="text[]")})']
    return [f's.item_key = ANY({b.bind(list(scope.item_words_keys), cast="bigint[]")})']
