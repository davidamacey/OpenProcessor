"""The filter field the embedding scatter answers: ``viz_box`` (lane S8b).

A box on the scatter is asked per candidate row by the primary key of ``item_projections``
(``item_key``): the row's own coordinates are tested, so the cost follows the rows the other
conjuncts leave, never the table. No index on the coordinates exists and none is needed: a box is a
view over an already narrowed list, and ``viz_box`` never leads a statement.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter

FIELDS: Final = frozenset({'viz_box'})


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """The conjunct of ``viz_box`` over ``item_state s``."""
    del scope
    if f.viz_box is None:
        return []
    x1, y1, x2, y2 = (b.bind(v) for v in f.viz_box)
    on_box = f'p.x BETWEEN {x1} AND {x2} AND p.y BETWEEN {y1} AND {y2}'
    return [f'EXISTS (SELECT 1 FROM item_projections p WHERE p.item_key = s.item_key AND {on_box})']  # nosec B608  the box values are bound names
