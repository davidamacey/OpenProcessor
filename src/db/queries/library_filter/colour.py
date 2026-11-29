"""The colour family: photos with any of the colours named among the (up to three) the engine found.

One ``EXISTS`` probe of ``photo_signals`` by its primary key ``photo_key`` with the array overlap
``colours && ARRAY[...]`` of the stored colour indexes (:data:`src.domain.colours.PALETTE` order), TRUE or
FALSE, never NULL: a photo with no colours counted (``colours IS NULL``, photos ingested before colours
were read) overlaps nothing. The project is in the probe, so the GIN index
``ix_photo_signals_colours (project_id, colours)`` serves the planner when the colour is selective
([PostgreSQL 18, GIN built-in operator classes](https://www.postgresql.org/docs/18/gin.html#GIN-BUILTIN-OPCLASSES):
``array_ops`` answers ``&&``). No rule field: the filter is a way to show a list.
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
    project = b.bind(scope.project_id, cast='uuid')
    wanted = b.bind(_indexes(value), cast='smallint[]')
    return (
        'EXISTS (SELECT 1 FROM photo_signals g WHERE g.photo_key = s.photo_key '  # nosec B608  constant fragments; values are bound
        f'AND g.project_id = {project} AND g.colours && {wanted})'
    )


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``colour`` of ``f``: photos with any of the colours named."""
    return [] if not f.colour else [condition('colour', 'in', list(f.colour), scope, b)]
