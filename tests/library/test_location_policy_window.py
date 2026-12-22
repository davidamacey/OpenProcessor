"""Between a tightened ``location_policy`` and the end of its purge the rows still hold what the old policy
kept: every reader serves no more than the current policy, and no exclusion rule hides less than it did."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _video_fakes import IMAGE_ID, World, install, point_rows, track_row

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import exclusions, place
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_track_reads, phone_hints
from src.domain.geo_box import GeoBox
from src.domain.library_visibility import ActiveRule
from src.schemas.curation.library_browse import FacetsQuery, PlacesQuery
from src.schemas.curation.library_metadata import TrackQuery, TracksQuery
from src.schemas.curation.map import LibraryMapRoutesQuery
from src.services.curation import map_cells
from src.services.library import facets, map as library_map, place_list
from src.services.library.exclusion_filters import ViewFilter
from src.services.library.memories.eligibility import Eligibility
from src.services.library.metadata import batch_edit, tracks
from src.services.library.video.track import read_video_track
from src.services.phone import title_facts
from tests._fake_args import fake_as, fake_session, present


PROJECT = uuid.UUID(int=7)
TOWN = 2267057
EXACT = (38.7234567, -9.1234567)
COARSE = (38.72, -9.12)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@contextlib.asynccontextmanager
async def _tx(*_a: Any) -> Any:
    yield


def _scope(policy: str) -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy=policy)


def _policy_is(monkeypatch: pytest.MonkeyPatch, module: Any, policy: str) -> None:
    async def read(*_a: Any) -> str:
        return policy

    monkeypatch.setattr(module.settings_repo, 'location_policy_in', read)


# --- the places list, the facet and the place filter ----------------------------------------------


@pytest.mark.parametrize(
    ('policy', 'level', 'read'),
    [
        ('store', 'locality', True),
        ('store', 'point', True),
        ('store_coarse', 'country', True),
        ('store_coarse', 'admin1', True),
        ('store_coarse', 'locality', False),
        ('store_coarse', 'point', False),
        ('drop', 'country', False),
    ],
)
def test_the_places_list_names_no_more_than_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str, level: str, read: bool
) -> None:
    asked: list[str] = []

    async def scope_for(*_a: Any) -> LibraryScope:
        return _scope(policy)

    async def place_groups(_s: Any, level: str, *_a: Any, **_k: Any) -> list[Any]:
        asked.append(level)
        return []

    async def nothing(*_a: Any) -> dict[Any, Any]:
        return {}

    monkeypatch.setattr(place_list, 'project_tx', _tx)
    monkeypatch.setattr(place_list, 'project_api_base', lambda: '/p')
    monkeypatch.setattr(place_list.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(place_list.reads, 'place_groups', place_groups)
    monkeypatch.setattr(place_list.reads, 'admin1_names', nothing)
    monkeypatch.setattr(place_list.reads, 'point_names', nothing)
    monkeypatch.setattr(place_list.photo_reads, 'pin_pictures', nothing)
    monkeypatch.setattr(place_list, 'covers_by_key', nothing)

    got = run(
        place_list.places(fake_session(), PROJECT, PlacesQuery.model_validate({'level': level}))
    )

    assert got.places == []
    assert asked == ([level] if read else [])


@pytest.mark.parametrize(('policy', 'read'), [('store_coarse', True), ('drop', False)])
def test_the_country_facet_counts_nothing_under_drop(
    monkeypatch: pytest.MonkeyPatch, policy: str, read: bool
) -> None:
    async def scope_for(*_a: Any) -> LibraryScope:
        return _scope(policy)

    async def facet_rows(*_a: Any) -> list[Any]:
        return [('country:PT', 'PT', 3, 1)]

    monkeypatch.setattr(facets, 'project_tx', _tx)
    monkeypatch.setattr(facets.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(facets, 'facet_rows', facet_rows)

    got = run(facets.facets(fake_session(), PROJECT, FacetsQuery(fields=['place_country'])))

    assert [v.value for v in got.fields['place_country']] == (['country:PT'] if read else [])
    assert got.values_total['place_country'] == (1 if read else 0)


@pytest.mark.parametrize('key', [f'locality:{TOWN}', f'point:{uuid.UUID(int=3)}'])
def test_the_place_filter_finds_nothing_by_a_town_or_a_landmark_under_store_coarse(
    key: str,
) -> None:
    b = Binder()
    assert place.condition('place', 'contains_any', [key], _scope('store_coarse'), b) == 'FALSE'
    assert b.params == {}


def test_the_place_filter_still_finds_a_country_under_store_coarse() -> None:
    b = Binder()
    sql = place.condition(
        'place', 'contains_any', [f'locality:{TOWN}', 'country:PT'], _scope('store_coarse'), b
    )
    assert 'pp.country_code' in sql
    assert 'geonames_id' not in sql
    assert list(b.params.values()) == ['PT']


TOWN_RULE = ActiveRule(1, 'place', 'hide', {'country_code': 'PT', 'locality': TOWN})


@pytest.mark.parametrize(('policy', 'by_town'), [('store', True), ('store_coarse', False)])
def test_a_rule_that_hides_a_town_hides_its_region_once_no_town_is_kept(
    policy: str, by_town: bool
) -> None:
    """The purge strips every town, so a town rule that still asked for one would show the photos
    it hid."""
    tested = exclusions.predicate(TOWN_RULE, _scope(policy), Binder())
    hidden = exclusions.hidden_keys_sql([TOWN_RULE], _scope(policy), Binder())
    for sql in (tested, hidden):
        assert 'xg.admin1_code' in sql or by_town
        assert ('pp.geonames_id = ' in sql or 'xp.geonames_id = xg.geonames_id' in sql) == by_town


# --- the tracks: list, detail, video and map -------------------------------------------------------

LINE = {'type': 'LineString', 'coordinates': [[EXACT[1], EXACT[0]], [EXACT[1] + 0.0011, EXACT[0]]]}
START = dt.datetime(2023, 10, 10, 12, 0, tzinfo=dt.UTC)


def _card_row() -> dict[str, Any]:
    return {
        'track_key': 1,
        'track_id': uuid.UUID(int=1),
        'source_kind': 'gpx_file',
        'device': None,
        'file_name': 'day.gpx',
        'start_utc': START,
        'end_utc': START + dt.timedelta(minutes=5),
        'n_points': 3,
        'min_lon': EXACT[1],
        'min_lat': EXACT[0],
        'max_lon': EXACT[1] + 0.0011,
        'max_lat': EXACT[0] + 0.0011,
        'image_id': None,
        'simplified': LINE,
    }


def _finer(value: float) -> bool:
    return round(value, 2) != value


def _points_of(found: Any) -> list[float]:
    """Every coordinate a track answer holds."""
    out = list(found.bbox)
    out += [v for pair in found.line.coordinates for v in pair]
    out += [v for p in found.points for v in (p.lat, p.lon)]
    out += [v for p in found.photos_along for v in (p.lat, p.lon)]
    return out


def _tracks_world(monkeypatch: pytest.MonkeyPatch, policy: str) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def view(*_a: Any) -> ViewFilter:
        return ViewFilter((), {})

    async def total(*_a: Any, **_k: Any) -> Any:
        return tracks.Total(1, False, False)

    async def page(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        seen['read'] = True
        return [{**_card_row(), 'k0': START, 'k1': 1}]

    async def by_id(*_a: Any) -> dict[str, Any]:
        seen['read'] = True
        return _card_row()

    async def points(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        return [
            {'seq': i, 't_utc': START + dt.timedelta(seconds=i), 'lat': EXACT[0] + i * 1e-4,
             'lon': EXACT[1], 'alt_m': 20.0, 'speed_mps': 1.5}
            for i in range(3)
        ]  # fmt: skip

    async def along(*_a: Any, **kw: Any) -> list[dict[str, Any]]:
        seen['box'] = kw['box']
        return [
            {'photo_key': 5, 'image_id': uuid.UUID(int=5), 'content_sha256': b'x' * 32,
             'imohash': b'y' * 16, 'taken_utc': START, 'lat': EXACT[0], 'lon': EXACT[1]}
        ]  # fmt: skip

    async def redactions(*_a: Any) -> dict[int, Any]:
        return {5: None}

    monkeypatch.setattr(tracks, 'project_tx', _tx)
    monkeypatch.setattr(tracks, 'project_api_base', lambda: '/p')
    monkeypatch.setattr(tracks, 'view_filter', view)
    monkeypatch.setattr(tracks, 'track_total', total)
    monkeypatch.setattr(tracks, 'tracks_page', page)
    monkeypatch.setattr(tracks, 'track_by_id', by_id)
    monkeypatch.setattr(tracks, 'points_page', points)
    monkeypatch.setattr(tracks, 'photos_along', along)
    monkeypatch.setattr(tracks, 'covers_by_key', redactions)
    monkeypatch.setattr(tracks, 'served', lambda _r: {})
    monkeypatch.setattr(tracks, 'split_rows', lambda rows, *_a: (rows, None))
    _policy_is(monkeypatch, tracks, policy)
    return seen


def test_the_track_list_and_a_track_are_served_rounded_under_store_coarse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _tracks_world(monkeypatch, 'store_coarse')

    listed = run(tracks.list_tracks(fake_session(), PROJECT, TracksQuery()))
    found = present(
        run(tracks.track_detail(fake_session(), PROJECT, uuid.UUID(int=1), TrackQuery()))
    )

    assert not [v for v in [*listed.tracks[0].bbox, *_points_of(found)] if _finer(v)]
    assert [(p.alt_m, p.speed_mps) for p in found.points] == [(None, None)] * len(found.points)
    assert len(found.points) == 2  # one per 30 seconds, then the last
    assert not [v for v in seen['box'] if _finer(v)]


def test_a_track_is_served_as_stored_under_store(monkeypatch: pytest.MonkeyPatch) -> None:
    _tracks_world(monkeypatch, 'store')
    found = present(
        run(tracks.track_detail(fake_session(), PROJECT, uuid.UUID(int=1), TrackQuery()))
    )
    assert found.line.coordinates == LINE['coordinates']
    assert [p.alt_m for p in found.points] == [20.0, 20.0, 20.0]
    assert found.photos_along[0].lat == EXACT[0]


def test_no_track_is_served_under_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _tracks_world(monkeypatch, 'drop')

    listed = run(tracks.list_tracks(fake_session(), PROJECT, TracksQuery()))
    found = run(tracks.track_detail(fake_session(), PROJECT, uuid.UUID(int=1), TrackQuery()))

    assert (listed.tracks, listed.total, listed.next_cursor, found) == ([], 0, None, None)
    assert 'read' not in seen


def test_the_video_track_still_stored_in_full_is_served_coarse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = install(monkeypatch, World(policy='store_coarse'))
    world.embedded = [track_row(10, n_points=101, policy='store')]
    world.points = point_rows(10, [float(t) for t in range(101)])

    got = present(run(read_video_track(fake_session(), PROJECT, IMAGE_ID)))

    points = [p for s in got.segments for p in s.points]
    assert got.state == 'ok'
    assert not [v for p in points for v in (p.lat, p.lon) if _finer(v)]
    assert {(p.alt_m, p.speed_mps, p.heading_deg) for p in points} == {(None, None, None)}
    assert len(points) <= 6  # one per 30 seconds of 100, then the last
    assert not [v for v in present(got.bbox) if _finer(v)]
    assert not got.interpolate


def test_the_map_draws_coarse_lines_and_asks_a_coarse_box_under_store_coarse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[GeoBox | None] = []

    async def scope(*_a: Any) -> LibraryScope:
        return _scope('store_coarse')

    async def view(*_a: Any) -> ViewFilter:
        return ViewFilter((), {})

    async def map_routes(*_a: Any, **kw: Any) -> list[dict[str, Any]]:
        asked.append(kw['box'])
        return [_card_row()]

    monkeypatch.setattr(library_map, 'project_tx', _tx)
    monkeypatch.setattr(library_map.query, 'library_scope', scope)
    monkeypatch.setattr(library_map, 'view_filter', view)
    monkeypatch.setattr(library_track_reads, 'map_routes', map_routes)

    got = run(
        library_map.library_map_routes(
            fake_session(), PROJECT, LibraryMapRoutesQuery(),
            box=GeoBox(west=-9.12349, south=38.72341, east=-9.12301, north=38.72399),
        )
    )  # fmt: skip

    assert asked == [GeoBox(west=-9.13, south=38.72, east=-9.12, north=38.73)]
    assert not [
        v for f in got.features for pair in f.geometry.coordinates for v in pair if _finer(v)
    ]


def test_the_map_bounds_are_no_finer_than_the_policy() -> None:
    meta = map_cells.meta_of(
        'store_coarse', 2, 0, (-9.12349, 38.72341, -9.12301, 38.72399),
        tile_url='t', tile_attribution='a',
    )  # fmt: skip
    assert present(meta.bounds) == GeoBox(west=-9.13, south=38.72, east=-9.12, north=38.73)


# --- the phone's title facts and the preview of a location edit ------------------------------------


@pytest.mark.parametrize(
    ('policy', 'words'),
    [('store', ['Lisbon']), ('store_coarse', ['Lisbon District']), ('drop', [])],
)
def test_the_title_facts_name_no_more_than_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str, words: list[str]
) -> None:
    async def places_of(*_a: Any) -> list[Any]:
        return [title_facts.reads.PlaceOfMemory(1, 'Lisbon', '14', 'PT', 9)]

    async def nobody(*_a: Any) -> list[Any]:
        return []

    async def no_meanings(*_a: Any) -> dict[int, list[Any]]:
        return {}

    async def admin1(*_a: Any) -> dict[tuple[str, str], str]:
        return {('PT', '14'): 'Lisbon District'}

    async def language(*_a: Any) -> str:
        return 'en'

    monkeypatch.setattr(title_facts.reads, 'places_of', places_of)
    monkeypatch.setattr(title_facts.reads, 'people_of', nobody)
    monkeypatch.setattr(title_facts.meaning_reads, 'meanings_of_events', no_meanings)
    monkeypatch.setattr(title_facts.place_reads, 'admin1_names', admin1)
    monkeypatch.setattr(title_facts, '_language', language)
    _policy_is(monkeypatch, title_facts, policy)
    memory = phone_hints.WantingMemory(1, uuid.uuid4(), 'trip', START.date(), START.date(), 3, None)
    eligible = fake_as(Eligibility, SimpleNamespace(where=(), params={}))

    got = run(title_facts.read(fake_session(), PROJECT, [memory], eligible))

    assert got[1].places == words


@pytest.mark.parametrize(
    ('policy', 'before'), [('store', EXACT), ('store_coarse', COARSE), ('drop', (None, None))]
)
def test_the_preview_of_a_location_edit_shows_the_old_position_as_the_policy_allows(
    monkeypatch: pytest.MonkeyPatch, policy: str, before: tuple[float | None, float | None]
) -> None:
    async def read(**_k: Any) -> tuple[str, int]:
        return policy, 1

    async def position(lat: float, lon: float, alt: float | None) -> Any:
        return lat, lon, alt

    monkeypatch.setattr(batch_edit, 'read_location_policy', read)
    monkeypatch.setattr(batch_edit.edits, 'policy_position', position)

    plan = run(batch_edit.plan_of(PROJECT, 'location', {'lat': 1.0, 'lon': 2.0}))
    shown, _after = plan.show({'lat': EXACT[0], 'lon': EXACT[1]}, [])

    assert (shown['lat'], shown['lon']) == before
