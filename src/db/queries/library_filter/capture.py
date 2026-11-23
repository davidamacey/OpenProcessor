"""The capture family: the camera and lens a photo was taken with (``photo_capture``).

A test is an ``EXISTS`` probe of the photo's capture row by its primary key ``photo_key``, so a photo
with no capture row, or a NULL model, tests FALSE and ``NOT`` keeps it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.library_rules_schema import FacetSpec, RuleFieldSpecRow


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'camera_model', 'lens_model'})
RULE_FIELDS = (
    RuleFieldSpecRow('camera_model', 'Camera', 'string_list', ('in', 'not_in'), facet=True),
    RuleFieldSpecRow('lens_model', 'Lens', 'string_list', ('in', 'not_in'), facet=True),
)


# the capture row of each photo, by its primary key
FACETS = {
    name: FacetSpec(
        f'c.{name}',
        f'c.{name}',
        'JOIN photo_capture c ON c.photo_key = s.photo_key',
        f'c.{name} IS NOT NULL',
    )
    for name in ('camera_model', 'lens_model')
}


def _names(field: str, value: Any) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        msg = f'{field}: give a list of names'
        raise ValueError(msg)
    return sorted(set(value))


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    del scope
    if field in FIELDS and op in ('in', 'not_in'):
        names = b.bind(_names(field, value), cast='text[]')
        held = (
            f'EXISTS (SELECT 1 FROM photo_capture c WHERE c.photo_key = s.photo_key '  # nosec B608  constant fragments; values are bound
            f'AND c.{field} = ANY({names}))'
        )
        return held if op == 'in' else f'NOT {held}'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The camera and lens fields of ``f``: any of the names given."""
    out: list[str] = []
    for field in ('camera_model', 'lens_model'):
        value = getattr(f, field)
        if value:
            out.append(condition(field, 'in', list(value), scope, b))
    return out
