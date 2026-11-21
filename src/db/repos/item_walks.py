"""The walk sources of the object list's sorts (15b section 7, "walk path").

A sort whose key has no index on ``item_state`` walks the index of the table that holds the key:
``created_at``, ``crop_area_norm`` and ``crop_rank_in_image`` read ``items`` by X28, X29 and X30 and
join ``item_state`` by its primary key for the filter. ``item_state`` keeps copies of the three
(``created_at``, ``area``, ``rank``), written together with the ``items`` values, so the sort path
reads the copies and both paths serve the same rows in the same order.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.db.queries.keyset import Direction, SortKey, SortSpec, ValueKind, sort_spec


@dataclass(frozen=True)
class WalkSource:
    """Where a sort's walk reads: the keys written on ``items i`` (same ids and value kinds as the
    sort's own keys, so a cursor from either path decodes on the other), the ``FROM`` that joins
    ``item_state s`` and the conditions that bind ``items``."""

    spec: SortSpec
    from_sql: str = 'items i JOIN item_state s ON s.item_key = i.item_key'
    conditions: tuple[str, ...] = ('i.project_id = :flt_project',)


# sort field -> (column of ``items i``, value kind)
_ITEMS_KEYS: dict[str, tuple[str, ValueKind]] = {
    'created_at': ('i.created_at', 'timestamptz'),
    'crop_area_norm': ('i.sort_area', 'real'),
    'crop_rank_in_image': ('i.sort_rank', 'bigint'),
}


def items_walk(field: str, sort_id: str, way: Direction) -> WalkSource | None:
    """The walk of ``field`` over an ``items`` index, or ``None`` when it has none."""
    found = _ITEMS_KEYS.get(field)
    if found is None:
        return None
    column, kind = found
    key = SortKey(column, kind, way)
    return WalkSource(sort_spec(sort_id, [key], tiebreak='i.crop_id', tiebreak_kind='uuid'))
