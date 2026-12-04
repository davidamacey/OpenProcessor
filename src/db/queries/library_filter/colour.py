"""The colour family: photos with any of the colours named among the (up to three) the engine found.

The photos that have a ``photo_colours`` row of one of the wanted colours (:data:`src.domain.colours.PALETTE`
indexes), read through ``ix_photo_colours_strength (project_id, colour, ...)`` for the bound project: the test is
``colour = ANY(:wanted)`` on ``smallint``, an equality that is ``LEAKPROOF``, so the planner may use the index
below the row-level security policy ([PostgreSQL 18, Row Security
Policies](https://www.postgresql.org/docs/18/ddl-rowsecurity.html)). TRUE or FALSE, never NULL: a photo with no
colour rows (none prominent, or ingested before colours were read) is in no colour. No rule field: the filter is
a way to show a list; the list of one colour by strength is :mod:`src.services.library.colours`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.colours import index_of


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'colour'})
RULE_FIELDS = ()


def _indexes(value: Any) -> list[int]:
    if not isinstance(value, list | tuple) or not value:
        msg = 'colour: give a list of colour names'
        raise ValueError(msg)
    return sorted({index_of(name) for name in value})


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family: ``colour`` ``in`` a list of colour names.

    Raises:
        ValueError: another field or operator, an empty list, or a name no colour has.
    """
    if field != 'colour' or op != 'in':
        msg = f'{field}: the operator {op!r} is not served'
        raise ValueError(msg)
    if scope.project_id is None:
        msg = 'colour: a colour filter needs the bound project'
        raise ValueError(msg)
    wanted = b.bind(_indexes(value), cast='smallint[]')
    project = b.bind(scope.project_id, cast='uuid')
    return (
        's.photo_key IN (SELECT pc.photo_key FROM photo_colours pc '  # nosec B608  constant fragments; values are bound
        f'WHERE pc.project_id = {project} AND pc.colour = ANY({wanted}))'
    )


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``colour`` of ``f``: photos with any of the colours named."""
    return [] if not f.colour else [condition('colour', 'in', list(f.colour), scope, b)]
