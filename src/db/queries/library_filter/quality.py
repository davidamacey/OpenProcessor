"""The quality family: photos below the library's blur limit, or the others.

``low`` keeps a photo whose whole-picture sharpness (``photo_signals.sharpness``) is below
``LibraryScope.blur_max``, the ``blur_max`` of the library's culling profile read once per request;
``ok`` keeps every other photo, one whose sharpness was never measured included, so a photo is never
lost from both lists. A test is an ``EXISTS`` on ``photo_signals`` by its primary key, TRUE or FALSE,
never NULL; the partial index ``ix_photo_signals_blur (project_id, sharpness) WHERE sharpness IS NOT
NULL`` serves the planner when the limit is selective. No rule field: the filter is a way to show a
list, and the library setting ``hide_low_quality`` decides what the timeline leaves out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'quality'})
RULE_FIELDS = ()


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family. Raises ``ValueError`` for a scope that did not read the
    library's blur limit (the caller did not build it with ``library_scope``)."""
    if field != 'quality' or op != 'is' or value not in ('low', 'ok'):
        msg = f'{field}: the operator {op!r} is not served'
        raise ValueError(msg)
    limit = scope.blur_max if isinstance(scope, LibraryScope) else None
    if limit is None:
        msg = 'quality: the blur limit was not resolved for this request'
        raise ValueError(msg)
    low = (
        'EXISTS (SELECT 1 FROM photo_signals q WHERE q.photo_key = s.photo_key '  # nosec B608  constant fragments; values are bound
        f'AND q.sharpness IS NOT NULL AND q.sharpness < {b.bind(limit, cast="real")})'
    )
    return low if value == 'low' else f'NOT {low}'


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``quality`` of ``f``."""
    return [] if f.quality is None else [condition('quality', 'is', f.quality, scope, b)]
