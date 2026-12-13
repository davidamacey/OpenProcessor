"""The text family: words in a photo's title, caption, keywords and the text read in the picture.

Asked of the photo's search copy (``photo_search``) through ``op_photos_matching``, the definer function
that reads its GIN index ``ix_photo_search_doc`` for the bound project (``@@`` is not leakproof, so under
row-level security the index cannot serve it directly: ``schema_0024/definer_reads.py``). The words go
through ``websearch_to_tsquery('op_simple', ...)``
(https://www.postgresql.org/docs/18/textsearch-controls.html#TEXTSEARCH-PARSING-QUERIES): every word
must match, a quoted phrase must match exactly in sequence, ``or`` and ``-`` work as typed, and no
syntax a person types can make the statement fail. The copy holds every text of the photo, the text read on its
objects (a plate) included, under one weight, and no plate setting narrows the match (plan 15b). The configuration is ``op_simple`` (no stemming, accents ignored:
:mod:`src.db.search_config`), the one the copy is built with (:mod:`src.db.repos.search_copy`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.search_config import SEARCH_CONFIG
from src.domain.library_rules_schema import RuleFieldSpecRow


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'text'})
RULE_FIELDS = (RuleFieldSpecRow('text', 'Words in the photo', 'text', ('matches',)),)

CONFIG = SEARCH_CONFIG


def matches(words: str, b: Binder) -> str:
    """The photos whose search copy matches ``words`` (TRUE or FALSE, never NULL)."""
    return (
        's.photo_key IN (SELECT public.op_photos_matching('  # nosec B608  constant fragments; values are bound
        f"websearch_to_tsquery('{CONFIG}', {b.bind(words)})))"
    )


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    del scope
    if field == 'text' and op == 'matches':
        if not isinstance(value, str) or not value.strip():
            msg = 'text: give the words to find'
            raise ValueError(msg)
        return matches(value.strip(), b)
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``text`` of ``f``: photos whose title, caption, keywords or picture text hold the words."""
    if f.text is None or not f.text.strip():
        return []
    return [condition('text', 'matches', f.text, scope, b)]
