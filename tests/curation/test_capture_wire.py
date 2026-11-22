"""The item ``capture`` wire block and the capture-day band of the item filter (CM-2, plan 5.1)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from src.db.queries.item_filter.photos import _taken
from src.db.queries.item_filter.scope import Binder
from src.domain.item_filter import ItemFilter
from src.services.curation.capture_wire import CAPTURE_WIRE_FIELDS, capture_to_wire


STORED_BLOCK: dict[str, Any] = {
    'taken_local': '2024-03-05T14:22:11',
    'taken_utc': '2024-03-05T13:22:11',
    'camera_make': 'Acme',
    'has_location': True,
    'exif_status': 'ok',
    'parser': 'capture@1',
    'location': {'lat': 47.123456, 'lon': 8.987654},
    'altitude_m': 410.0,
    'location_precision': 'exact',
}


def test_the_wire_capture_is_a_whitelist_and_never_carries_a_position() -> None:
    wire = capture_to_wire(STORED_BLOCK)
    assert wire is not None
    assert set(wire) == set(CAPTURE_WIRE_FIELDS)
    assert wire['camera_make'] == 'Acme'
    assert wire['has_location'] is True
    assert '47.12' not in str(wire)
    assert not {'location', 'altitude_m', 'parser'} & set(wire)
    assert capture_to_wire(None) is None
    assert capture_to_wire({}) is None


def _midnight(day: int) -> dt.datetime:
    """The naive local wall-clock midnight the band binds."""
    return dt.datetime.combine(dt.date(2024, 3, day), dt.time.min)


def _band(**kw: Any) -> tuple[str | None, dict[str, Any]]:
    binder = Binder()
    return _taken(ItemFilter(**kw), binder, 'c'), binder.params


def test_the_taken_range_matches_utc_and_falls_back_to_local_when_there_is_no_utc() -> None:
    sql, params = _band(taken_from=dt.date(2024, 3, 5), taken_to=dt.date(2024, 3, 6))
    assert sql is not None
    assert 'c.taken_utc >=' in sql
    assert 'c.taken_utc IS NULL AND c.taken_local >=' in sql
    assert sorted(params.values(), key=str) == [
        _midnight(5),
        _midnight(5),
        _midnight(7),
        _midnight(7),
    ]


def test_a_one_sided_range_and_no_range() -> None:
    sql, params = _band(taken_to=dt.date(2024, 3, 5))
    assert sql is not None
    assert '>=' not in sql
    assert set(params.values()) == {_midnight(6)}
    assert _band() == (None, {})


def test_an_inverted_range_is_refused() -> None:
    with pytest.raises(ValueError, match='taken_from'):
        _band(taken_from=dt.date(2024, 3, 6), taken_to=dt.date(2024, 3, 5))
