"""A tightened ``location_policy`` covers every stored and served position (audit 3, items 2, 5 and 7)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import settings as settings_repo
from src.schemas.curation.library_search import SuggestQuery
from src.services.curation import location_policy_store as store
from src.services.library import photo_detail, search, settings, sightings, tiles, understand
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=7)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@contextlib.asynccontextmanager
async def _tx(_session: object, _project: object) -> Any:
    yield


def test_a_written_policy_forgets_what_was_purged_and_cut_under_the_old_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merged: list[dict[str, Any]] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield None

    async def project_id() -> uuid.UUID:
        return PROJECT

    async def put(_s: object, _p: object, **_k: Any) -> Any:
        return SimpleNamespace(location_policy='store', revision=4)

    async def merge(_s: object, _p: object, keys: dict[str, Any], *, by: str) -> None:
        merged.append(keys)

    monkeypatch.setattr(store, 'async_session_factory', lambda: session)
    monkeypatch.setattr(store, 'project_tx', _tx)
    monkeypatch.setattr(store, 'bound_project_id', project_id)
    monkeypatch.setattr(store.settings_repo, 'put_settings', put)
    monkeypatch.setattr(store.settings_repo, 'merge_library_keys', merge)

    run(store.write_location_policy('store', expected_revision=3))

    assert merged == [{'location_purged_policy': None, 'events_cut_policy': None}]


# --- readers, before the purge has run ------------------------------------------------------------

TOWN_ROW = {
    'country_code': 'PT', 'admin1': '14', 'admin1_name': 'Lisbon', 'locality': 'Sintra',
    'geonames_id': 9, 'point_gers_id': uuid.UUID(int=3), 'point_name': 'Pena Palace',
}  # fmt: skip


@pytest.mark.parametrize(
    ('policy', 'label'),
    [('store', 'Near Pena Palace, Sintra, Portugal'), ('store_coarse', 'Lisbon, Portugal'),
     ('drop', None)],
)  # fmt: skip
def test_the_photo_page_names_no_more_than_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str, label: str | None
) -> None:
    async def row(*_a: Any) -> dict[str, Any]:
        return TOWN_ROW

    monkeypatch.setattr(photo_detail.reads, 'place_row', row)

    place = run(photo_detail.place_of(fake_session(), 1, policy))

    assert (None if place is None else place.label) == label
    if policy == 'store_coarse':
        assert place is not None
        assert (place.locality, place.point) == (None, None)


@pytest.mark.parametrize(
    ('policy', 'alt_names_town', 'located'),
    [('store', True, True), ('store_coarse', False, True), ('drop', False, False),
     (None, False, False)],
)  # fmt: skip
def test_a_tile_names_a_town_and_a_position_only_as_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str | None, alt_names_town: bool, located: bool
) -> None:
    row = {
        'image_id': uuid.UUID(int=5), 'taken_local': dt.datetime.fromisoformat('2019-06-14T18:22'),
        'thumbhash': None, 'duration_s': None,
        'aspect': 1.5, 'content_sha256': b'\x01' * 32, 'imohash': b'\x02' * 16,
        'favourite': False, 'pick': 'none', 'locality': 'Sintra', 'stack_size': None,
        'live': False, 'projection': None, 'media_kind': 'photo', 'preview_ready': False,
        'archived': False, 'hidden': False, 'trashed': False, 'located': True, 'edited': False,
        'raw': False,
    }  # fmt: skip

    async def rows(*_a: Any) -> dict[int, Any]:
        return {1: row}

    async def styles(*_a: Any) -> dict[str, str]:
        return {}

    monkeypatch.setattr(tiles, 'tile_rows', rows)
    monkeypatch.setattr(tiles, 'surface_styles', styles)
    monkeypatch.setattr(tiles, 'project_api_base', lambda: '/p')
    scope: Any = SimpleNamespace(project_id=PROJECT, location_policy=policy)

    (tile,) = run(tiles.tiles_for(fake_session(), scope, [1]))

    assert ('Sintra' in tile.alt, 'location' in tile.badges) == (alt_names_town, located)


@pytest.mark.parametrize(
    ('policy', 'labels'),
    [('store', ['Portugal', 'Lisbon, Portugal', 'Sintra']),
     ('store_coarse', ['Portugal', 'Lisbon, Portugal']), ('drop', [])],
)  # fmt: skip
def test_suggestions_name_no_more_than_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str, labels: list[str]
) -> None:
    async def current(*_a: Any) -> str:
        return policy

    async def view(*_a: Any) -> Any:
        return SimpleNamespace(
            hidden_persons=frozenset(), where=(), params={}, hidden_classes=frozenset(),
            hidden_texts=frozenset({'p'}),
        )  # fmt: skip

    async def countries(*_a: Any) -> set[str]:
        return {'PT'}

    async def regions(*_a: Any) -> list[Any]:
        return [('PT', '14', 'Lisbon')]

    async def towns(*_a: Any) -> list[Any]:
        return [(9, 'Sintra', 'PT', '14', 'Lisbon')]

    async def none(*_a: Any) -> list[Any]:
        return []

    monkeypatch.setattr(search, 'project_tx', _tx)
    monkeypatch.setattr(search, 'view_filter', view)
    monkeypatch.setattr(settings_repo, 'location_policy_in', current)
    monkeypatch.setattr(search, '_suggest_names', lambda _p: [('PT', 'Portugal')])
    monkeypatch.setattr(search.reads, 'countries_held', countries)
    monkeypatch.setattr(search.reads, 'suggest_regions', regions)
    monkeypatch.setattr(search.reads, 'suggest_towns', towns)
    for name in ('suggest_people', 'suggest_keywords', 'suggest_albums', 'suggest_classes'):
        monkeypatch.setattr(search.reads, name, none)

    found = run(search.suggest(fake_session(), PROJECT, SuggestQuery(q='p')))

    assert [i.label for i in found.items] == labels


@pytest.mark.parametrize(
    ('policy', 'found'),
    [('store', ['lisbon', 'portugal', 'sintra']), ('store_coarse', ['lisbon', 'portugal']),
     ('drop', [])],
)  # fmt: skip
def test_the_chips_of_a_sentence_name_no_more_than_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str, found: list[str]
) -> None:
    async def current(*_a: Any) -> str:
        return policy

    async def countries(*_a: Any) -> set[str]:
        return {'PT'}

    async def places(*_a: Any) -> tuple[list[Any], list[Any]]:
        town = SimpleNamespace(geonames_id=9, name='Sintra', photos=2, keys=('sintra',))
        region = SimpleNamespace(
            country='PT', admin1_code='14', name='Lisbon', photos=2, keys=('lisbon',), aliases=()
        )
        return [town], [region]

    monkeypatch.setattr(settings_repo, 'location_policy_in', current)
    monkeypatch.setattr(understand.search_reads, 'countries_held', countries)
    monkeypatch.setattr(understand.reads, 'places', places)
    by_key = {name: [name] for name in ('portugal', 'lisbon', 'sintra')}

    view: Any = None
    got = run(understand._places(fake_session(), PROJECT, by_key, view, {}))

    assert sorted(got) == found


@pytest.mark.parametrize(
    ('policy', 'within', 'shown'),
    [('store', 'locality:9', 'Sintra'), ('store_coarse', 'locality:9', None),
     ('store_coarse', 'country:PT', 'Portugal'), ('drop', 'country:PT', 'no home')],
)  # fmt: skip
def test_the_inferred_home_is_named_no_finer_than_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str, within: str, shown: str | None
) -> None:
    fact = SimpleNamespace(
        kind=settings.HOME, source=settings.INFERRED, centre=(1.0, 2.0), within=within,
        first_seen=dt.date(2020, 1, 1),
    )  # fmt: skip

    async def current(*_a: Any) -> str:
        return policy

    async def stored(*_a: Any) -> list[Any]:
        return [SimpleNamespace(fact=fact)]

    async def names(*_a: Any) -> dict[int, str]:
        return {9: 'Sintra'}

    monkeypatch.setattr(settings_repo, 'location_policy_in', current)
    monkeypatch.setattr(settings.graph_entities, 'frequent_places', stored)
    monkeypatch.setattr(settings.events_repo, 'locality_names', names)
    monkeypatch.setattr(
        settings, 'home_model', lambda *_a: SimpleNamespace(at=lambda _day: fact.centre)
    )

    got = run(settings.home_inferred(fake_session(), PROJECT, settings.LibraryValues()))

    if shown == 'no home':
        assert got is None
    else:
        assert got is not None
        assert (None if got.place is None else got.place.name) == shown


@pytest.mark.parametrize(
    ('policy', 'served'),
    [('store', (38.7234567, -9.1234567)), ('store_coarse', (38.72, -9.12)), ('drop', None),
     (None, None)],
)  # fmt: skip
def test_the_sightings_of_a_vehicle_serve_positions_as_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str | None, served: tuple[float, float] | None
) -> None:
    seen = {
        'kind': 'p', 'ref': 1, 'seen': dt.datetime.fromisoformat('2020-01-01T00:00'),
        'image_id': uuid.UUID(int=5), 'lat': 38.7234567, 'lon': -9.1234567, 'best_t_s': None,
        'crop_id': uuid.UUID(int=6), 'box_id': 'b1',
    }  # fmt: skip

    async def visible(*_a: Any) -> Any:
        return SimpleNamespace(location_policy=policy), None

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def rows(*_a: Any, **_k: Any) -> list[Any]:
        return [seen]

    monkeypatch.setattr(sightings, 'project_tx', _tx)
    monkeypatch.setattr(sightings.vehicles, 'visible', visible)
    monkeypatch.setattr(sightings, '_too_many', nothing)
    monkeypatch.setattr(sightings, '_both', rows)

    query: Any = SimpleNamespace(from_utc=None, to_utc=None)
    drawn = run(sightings.vehicle_map(fake_session(), PROJECT, 'v', query))
    points = [(p.lat, p.lon) for segment in drawn.segments for p in segment]

    assert points == ([] if served is None else [served])
    place = sightings._place(seen, policy)
    assert (None if place is None else (place.lat, place.lon)) == served
