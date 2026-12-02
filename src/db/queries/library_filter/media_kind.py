"""The media-kind family: only videos, or only photos (still pictures).

One equality on ``photo_state.media_kind`` of the row the list already reads, null-free (the column is NOT
NULL). The value is checked against ``MEDIA_KINDS`` and written into the statement as a literal, not bound:
the Videos list is read through the partial index ``ix_photo_state_videos`` (``WHERE media_kind = 'video'``),
which the planner can use only when the statement carries the same constant. No rule field and no facet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.models.photos import MEDIA_KINDS


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'media_kind'})
RULE_FIELDS = ()


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """The one null-free test of this family: ``media_kind`` ``is`` ``photo`` or ``video``."""
    del scope, b
    if field not in FIELDS or op != 'is':
        msg = f'{field}: the operator {op!r} is not served'
        raise ValueError(msg)
    if value not in MEDIA_KINDS:
        msg = f'media_kind: give one of {", ".join(MEDIA_KINDS)}'
        raise ValueError(msg)
    return f"s.media_kind = '{value}'"  # nosec B608  one of the constant MEDIA_KINDS


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The media-kind term of ``f``, when it is set."""
    return [] if f.media_kind is None else [condition('media_kind', 'is', f.media_kind, scope, b)]
