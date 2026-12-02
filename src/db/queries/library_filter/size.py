"""The size family: photos whose stored file is at least ``size_min_bytes`` and at most ``size_max_bytes``.

One ``EXISTS`` probe of ``photos`` by its primary key ``photo_key`` (``photos.size_bytes`` is the file
as stored), TRUE or FALSE, never NULL; the list is still walked in its own order (``ix_photo_state_taken``
for the timeline), so a size filter alone is a filter over that walk, not an index of its own. No rule
field: the filter is a way to show a list, and the grammar's numeric ranges are a later step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'size_min_bytes', 'size_max_bytes'})
RULE_FIELDS = ()
_OPERATORS = {'size_min_bytes': ('gte', '>='), 'size_max_bytes': ('lte', '<=')}


def _bytes(field: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f'{field}: give a size in bytes, 0 or more'
        raise ValueError(msg)
    return value


def _within(bounds: dict[str, int], b: Binder) -> str:
    tests = [
        f'p.size_bytes {_OPERATORS[field][1]} {b.bind(value, cast="bigint")}'
        for field, value in bounds.items()
    ]
    return (
        'EXISTS (SELECT 1 FROM photos p WHERE p.photo_key = s.photo_key '  # nosec B608  constant fragments; values are bound
        f'AND p.project_id = s.project_id AND {" AND ".join(tests)})'
    )


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family: ``size_min_bytes`` ``gte`` or ``size_max_bytes`` ``lte``."""
    del scope
    if field not in FIELDS or op != _OPERATORS[field][0]:
        msg = f'{field}: the operator {op!r} is not served'
        raise ValueError(msg)
    return _within({field: _bytes(field, value)}, b)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The size fields of ``f`` as one probe (``scope`` is not read: a size needs no policy)."""
    del scope
    bounds = {
        name: _bytes(name, value)
        for name in ('size_min_bytes', 'size_max_bytes')
        if (value := getattr(f, name)) is not None
    }
    return [_within(bounds, b)] if bounds else []
