"""``home_inferred`` of ``src/services/library/settings.py``: the residence the graph found that is valid on the
library's day, never one that comes from the ``home_place`` setting."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.domain.graph_places import HOME, INFERRED, SETTING, PlaceFact, StoredPlace
from src.services.library import settings
from src.services.system_capabilities import PlateTextStatus
from tests._server_settings_fake import serve_models_off


PROJECT = uuid.UUID(int=31)
NOW = dt.datetime(2026, 12, 4, 12, 0, tzinfo=dt.UTC)


def _home(
    centre: tuple[float, float],
    start: dt.date | None,
    end: dt.date | None,
    source: str = INFERRED,
    within: str | None = 'locality:5',
) -> StoredPlace:
    fact = PlaceFact(HOME, centre, 100.0, start, end, 4, start, end, source, within)
    return StoredPlace(1, fact)


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> list[StoredPlace]:
    rows: list[StoredPlace] = []

    async def frequent(*_a: Any) -> list[StoredPlace]:
        return rows

    async def ref(_s: Any, key: str | None) -> Any:
        return None if key is None else SimpleNamespace(key=key)

    async def policy(*_a: Any) -> str:
        return 'store'

    monkeypatch.setattr(settings.repo, 'location_policy_in', policy)
    monkeypatch.setattr(settings.graph_entities, 'frequent_places', frequent)
    monkeypatch.setattr(settings, 'place_ref', ref)
    return rows


def _ask() -> Any:
    return asyncio.run(
        settings.home_inferred(cast('Any', None), PROJECT, settings.LibraryValues(), NOW)
    )


def test_the_home_valid_today_is_served_with_its_place_and_first_day(
    stored: list[StoredPlace],
) -> None:
    stored.append(_home((1.0, 2.0), dt.date(2015, 1, 1), dt.date(2020, 1, 1)))
    stored.append(_home((3.0, 4.0), dt.date(2020, 2, 1), None, within='locality:9'))
    got = _ask()
    assert got is not None
    assert (got.place.key, got.since) == ('locality:9', dt.date(2020, 2, 1))


def test_a_home_from_the_setting_is_not_an_inference(stored: list[StoredPlace]) -> None:
    stored.append(_home((1.0, 2.0), None, None, source=SETTING))
    assert _ask() is None


def test_no_home_serves_nothing(stored: list[StoredPlace]) -> None:
    assert _ask() is None


PLATES = PlateTextStatus(True, None, 'ok', 'pair')


async def _no_plate_reading(*_a: Any) -> dict[str, Any]:
    return {
        'plate_text_mode': 'raw',
        'plate_text_available': True,
        'plate_text_unavailable_reason': None,
        'plate_text_reader': 'pair',
    }


def test_the_settings_answer_carries_the_inferred_home_and_its_day(
    stored: list[StoredPlace], monkeypatch: pytest.MonkeyPatch
) -> None:
    stored.append(_home((3.0, 4.0), dt.date(2020, 2, 1), None, within='country:PT'))

    async def place(_s: Any, key: str | None) -> Any:
        from src.schemas.curation.library_organise import PlaceRef

        return None if key is None else PlaceRef(key=key, name='Portugal')

    monkeypatch.setattr(settings, 'place_ref', place)
    monkeypatch.setattr(settings, '_plate_reading', _no_plate_reading)
    serve_models_off(monkeypatch)
    wire = asyncio.run(
        settings._wire(cast('Any', None), PROJECT, settings.LibraryValues(), plates=PLATES)
    )
    assert wire.home_inferred is not None
    assert wire.home_inferred.key == 'country:PT'
    assert wire.home_inferred_since == dt.date(2020, 2, 1)
    assert 'home_place_suggestion' not in wire.model_dump()
