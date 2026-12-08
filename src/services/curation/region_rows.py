"""The row shape of the region list routes: one row per matched box, or per item.

``GET /regions``, ``GET /regions/training_candidates``, ``GET /regions/suspected_false_positives``,
the region-cluster listings and the items of ``POST /regions/batch_status`` all return *rows*: the
full wire item (:func:`~src.services.curation.wire.serialize_item`) plus ``region_box_id``, the box
the row is about (``None`` for an item-level row), plus the route's own row keys. The reads that
find the rows are :mod:`src.services.curation.region_box_page`.
"""

from __future__ import annotations

from typing import Any


def row_key(crop_id: str, box_id: str | None) -> str:
    """The stable, non-empty, list-unique key of a region row: one row per
    ``(crop_id, box_id)``, and one item-level row (``box_id`` ``None``) per
    ``crop_id``. ``region_box_id`` stays ``null`` on an item-level row (it is
    the write key for box routes and an item has no box to write); a UI keys
    its list on ``row_key``."""
    return f'{crop_id}#{box_id or "item"}'


def as_row(item: dict[str, Any], box_id: str | None, **row_keys: Any) -> dict[str, Any]:
    """``item`` (a wire item) as a row about ``box_id`` (``None``: item-level)."""
    return {
        **item,
        'region_box_id': box_id,
        'row_key': row_key(str(item.get('crop_id') or ''), box_id),
        **row_keys,
    }


__all__ = ['as_row', 'row_key']
