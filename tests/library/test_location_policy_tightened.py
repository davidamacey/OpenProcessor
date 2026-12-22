"""A tightened ``location_policy`` covers every stored and served position (audit 3, items 2, 5 and 7)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from _metadata_world import Shot, state, world
from _video_object_world import object_world
from near_duplicates.conftest import make_project

from src.db.repos import settings as settings_repo
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import CaptureCorrected
from src.domain.claims import Claim, ClaimDraft, Subject, commit
from src.domain.fold_gallery_state import PhotoCaptureView
from src.domain.fold_photo import fold_photo
from src.schemas.curation.library_search import SuggestQuery
from src.services.curation import location_policy_store as store
from src.services.library import photo_detail, search, settings, sightings, tiles, understand
from src.services.library.metadata import edits
from src.services.library.video import track_places
from src.services.periodic import library_places as places_tick
from src.services.source_backfill import location_purge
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

    async def hold(*_a: Any) -> None:
        return None

    monkeypatch.setattr(store.settings_repo, 'lock_location_policy_change', hold)

    run(store.write_location_policy('store', expected_revision=3))

    assert merged == [{'location_purged_policy': None, 'events_cut_policy': None}]


# --- the fold: the one writer of a photo's effective position -------------------------------------

WALL = dt.datetime.fromisoformat('2019-05-01T12:00')
FILE = PhotoCaptureView(lat=38.7234567, lon=-9.1234567)


def _claim(payload: CaptureCorrected, n: int = 1) -> Claim:
    draft = ClaimDraft(
        ActorKind.HUMAN, 'api', str(uuid.UUID(int=1)), ClaimKind.CAPTURE_CORRECTED,
        Subject(SubjectKind.MEDIA, photo_key=5), payload,
    )  # fmt: skip
    return commit(draft, claim_id=n, at=dt.datetime(2026, 1, n, tzinfo=dt.UTC))


BY_HAND = _claim(
    CaptureCorrected(lat=47.123456, lon=8.987654, taken_local=WALL, location_source='user')
)


@pytest.mark.parametrize(('claims', 'lat', 'lon'), [([], 38.72, -9.12), ([BY_HAND], 47.12, 8.99)])
def test_the_fold_rounds_every_position_under_store_coarse(
    claims: list[Claim], lat: float, lon: float
) -> None:
    row = fold_photo(FILE, claims, location_policy='store_coarse')
    assert (row.lat, row.lon) == (lat, lon)


@pytest.mark.parametrize('claims', [[], [BY_HAND]])
def test_the_fold_keeps_no_position_under_drop_and_keeps_the_corrected_time(
    claims: list[Claim],
) -> None:
    row = fold_photo(FILE, claims, location_policy='drop')
    assert (row.lat, row.lon, row.location_source) == (None, None, None)
    assert row.taken_local == (WALL if claims else None)


def test_the_writer_folds_under_the_policy_read_in_its_own_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.repos import photo_state

    written: list[dict[str, Any]] = []

    async def nothing(*_a: Any, **_k: Any) -> Any:
        return {}

    async def inputs(*_a: Any) -> Any:
        return {5: FILE}, {}, {5: None}

    async def claims(*_a: Any) -> Any:
        return {5: [BY_HAND]}

    async def policy(*_a: Any) -> str:
        return 'drop'

    async def upsert(_s: Any, _m: Any, rows: Any, **_k: Any) -> list[Any]:
        written.extend(rows)
        return []

    for name in ('lock_photos', 'clocks_of_library', 'store_photo_exclusions',
                 'recount_persons_of_photos', '_insert_timeline'):  # fmt: skip
        monkeypatch.setattr(photo_state, name, nothing)
    monkeypatch.setattr(photo_state, '_inputs', inputs)
    monkeypatch.setattr(photo_state, 'load_photo_claims', claims)
    monkeypatch.setattr(photo_state, 'upsert_returning', upsert)
    monkeypatch.setattr(settings_repo, 'location_policy_for_write', policy)

    run(photo_state.store_photo_states(fake_session(), PROJECT, [5]))

    assert [(r['lat'], r['lon']) for r in written] == [(None, None)]


# --- the purge step -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy', 'limit'), [('drop', 'clear_places'), ('store_coarse', 'strip_towns')]
)
def test_a_purge_page_locks_refolds_and_limits_places_and_video_tracks(
    monkeypatch: pytest.MonkeyPatch, policy: str, limit: str
) -> None:
    calls: list[tuple[Any, ...]] = []

    def record(name: str, value: Any = None) -> Any:
        async def call(*args: Any, **_k: Any) -> Any:
            calls.append((name, *args[1:]))
            return value

        return call

    monkeypatch.setattr(location_purge, 'photo_page', record('photo_page', [1, 2]))
    monkeypatch.setattr(location_purge, 'lock_photos', record('lock_photos', [1, 2]))
    monkeypatch.setattr(location_purge, 'located_captures', record('located_captures', []))
    monkeypatch.setattr(location_purge, 'is_library', record('is_library', True))
    monkeypatch.setattr(location_purge, 'store_photo_states', record('store_photo_states', 1))
    monkeypatch.setattr(location_purge.places_repo, 'pending_photos', record('pending_photos', []))
    monkeypatch.setattr(location_purge.places_repo, 'clear_places', record('clear_places', 0))
    monkeypatch.setattr(location_purge.places_repo, 'strip_towns', record('strip_towns', 0))
    monkeypatch.setattr(location_purge.track_places_repo, 'limit_positions', record('video'))
    monkeypatch.setattr(location_purge.videos_repo, 'limit_captures', record('capture'))

    page = run(location_purge.purge_page(fake_session(), PROJECT, policy, 0))

    assert page == location_purge.PageCounts(2, 1)
    assert [c[0] for c in calls][:2] == ['photo_page', 'lock_photos']
    assert ('store_photo_states', PROJECT, [1, 2]) in calls
    assert (limit, [1, 2]) in calls
    assert ('video', [1, 2], policy) in calls
    assert ('capture', [1, 2], policy) in calls


@pytest.mark.parametrize('policy', ['drop', 'store_coarse'])
def test_the_end_of_a_purge_walk_limits_the_tracks_and_the_graph_s_places(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    calls: list[tuple[Any, ...]] = []

    def record(name: str, value: Any = None) -> Any:
        async def call(*args: Any, **_k: Any) -> Any:
            calls.append((name, *args[1:]))
            return value

        return call

    monkeypatch.setattr(location_purge, 'photo_page', record('photo_page', []))
    monkeypatch.setattr(location_purge, 'purge_tracks', record('tracks', 0))
    monkeypatch.setattr(location_purge.graph_repo, 'limit_centres', record('centres'))

    page = run(location_purge.purge_page(fake_session(), PROJECT, policy, 9))

    assert page == location_purge.PageCounts(None, 0)
    assert calls[1:] == [('tracks', PROJECT, policy), ('centres', PROJECT, policy)]


@pytest.mark.parametrize(
    ('row', 'recorded'),
    [
        (SimpleNamespace(location_policy='drop', revision=3), True),
        (SimpleNamespace(location_policy='drop', revision=4), False),  # changed during the walk
        (SimpleNamespace(location_policy='store', revision=3), False),
        (None, False),
    ],
)
def test_a_walk_is_recorded_only_while_the_settings_it_started_under_stand(
    monkeypatch: pytest.MonkeyPatch, row: Any, recorded: bool
) -> None:
    merged: list[dict[str, Any]] = []

    async def get(_s: object, _p: object, *, for_update: bool = False) -> Any:
        assert for_update
        return row

    async def merge(_s: object, _p: object, keys: dict[str, Any], *, by: str) -> None:
        merged.append(keys)

    monkeypatch.setattr(settings_repo, 'get_settings', get)
    monkeypatch.setattr(settings_repo, 'merge_library_keys', merge)

    got = run(location_purge.record_purged(fake_session(), PROJECT, 'drop', 3))

    assert got is recorded
    assert merged == ([{'location_purged_policy': 'drop'}] if recorded else [])


# --- the tick that starts a purge nobody started --------------------------------------------------


@pytest.mark.parametrize(
    ('policy', 'library', 'kind', 'started'),
    [
        ('drop', {}, 'library', True),
        ('store_coarse', {'location_purged_policy': 'drop'}, 'library', True),
        ('drop', {}, 'workspace', True),
        ('drop', {'location_purged_policy': 'drop'}, 'workspace', False),
        ('store', {}, 'workspace', False),
    ],
)
def test_the_tick_starts_the_purge_while_the_record_is_behind_the_policy(
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    library: dict[str, Any],
    kind: str,
    started: bool,
) -> None:
    jobs: list[tuple[str, str, Any]] = []
    project = SimpleNamespace(id=PROJECT, slug='p', record=SimpleNamespace(kind=kind))

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield None

    async def each(_key: Any, one: Any, *, task: str) -> None:
        await one(project)

    async def get(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(location_policy=policy, revision=2, library=library)

    async def start(_project: Any, job: str, key: str, *, params: Any = None) -> bool:
        jobs.append((job, key, params))
        return True

    async def waiting(*_a: Any, **_k: Any) -> list[int]:
        return []

    monkeypatch.setattr(places_tick, 'async_session_factory', lambda: session)
    monkeypatch.setattr(places_tick, 'project_tx', _tx)
    monkeypatch.setattr(places_tick, 'for_each_project', each)
    monkeypatch.setattr(places_tick, 'start_job_or_busy', start)
    monkeypatch.setattr(places_tick.repo, 'pending_photos', waiting)
    monkeypatch.setattr(settings_repo, 'get_settings', get)

    run(places_tick.tick(now=7200.0))

    expected = ('source_backfill', 'location_purge:p:2:2', {'steps': ['location_purge']})
    assert jobs == ([expected] if started else [])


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


@pytest.mark.parametrize(
    ('policy', 'best'), [('store', (38.7234567, -9.1234567)), ('store_coarse', (38.72, -9.12)),
                         ('drop', None)],
)  # fmt: skip
def test_a_video_placed_from_exact_points_stores_positions_within_the_policy(
    monkeypatch: pytest.MonkeyPatch, policy: str, best: tuple[float, float] | None
) -> None:
    exact = (38.7234567, -9.1234567)
    stored: list[Any] = []

    async def clock(*_a: Any) -> Any:
        return SimpleNamespace(start_utc=None)

    async def spans(*_a: Any) -> list[Any]:
        return [object()]

    async def segments(*_a: Any) -> Any:
        return [], False

    async def keep(_s: Any, _photo: int, places: Any) -> None:
        stored.extend(places)

    async def nothing(*_a: Any) -> int:
        return 0

    monkeypatch.setattr(track_places.repo, 'lock_analysed_video', clock)
    monkeypatch.setattr(track_places.repo, 'track_spans', spans)
    monkeypatch.setattr(track_places.repo, 'store_places', keep)
    monkeypatch.setattr(track_places, '_segments', segments)
    monkeypatch.setattr(track_places, 'record_ledger', nothing)
    monkeypatch.setattr(
        track_places,
        'place_track',
        lambda *_a, **_k: track_places.TrackPlace(1, None, None, exact, exact, exact, 12.0),
    )

    run(track_places.place_video(fake_session(), PROJECT, 77, analyser=5, policy=policy))

    (place,) = stored
    assert (place.start, place.end, place.best) == (best, best, best)
    assert place.path_m == (None if policy == 'drop' else 12.0)


# --- against PostgreSQL ---------------------------------------------------------------------------

LAT, LON = 38.7234567, -9.1234567
BY_PERSON = dt.datetime.fromisoformat('2020-02-03T04:05:00')


def _sql(pg: Any, statement: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cur = conn.execute(statement, params)
        return cur.fetchall() if cur.description else []


def _set_policy(pg: Any, project: uuid.UUID, policy: str) -> None:
    _sql(
        pg,
        'INSERT INTO project_settings (project_id, location_policy, updated_by) VALUES (%s, %s, %s) '
        'ON CONFLICT (project_id) DO UPDATE SET location_policy = excluded.location_policy',
        project, policy, 'test',
    )  # fmt: skip


async def _purge(project: uuid.UUID, policy: str) -> None:
    after = 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            page = await location_purge.purge_page(session, project, policy, after)
        if page.last_photo_key is None:
            return
        after = page.last_photo_key


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.parametrize(
    ('policy', 'position'), [('drop', (None, None)), ('store_coarse', (47.12, 8.99))]
)
def test_a_place_set_by_hand_follows_a_tightened_policy_and_the_time_stays(
    pg: Any, policy: str, position: tuple[float | None, float | None]
) -> None:
    async def go() -> int:
        made = await world(pg, f'tighten-{policy[:4]}', [Shot(lat=LAT, lon=LON)])
        key = made.keys[0]
        with made.bound():
            await edits.edit_location(made.project, [key], lat=47.123456, lon=8.987654)
            change = edits.TimeChange(set_taken_local=BY_PERSON)
            await edits.edit_capture_time(made.project, [key], change)
        _sql(
            pg,
            'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, country_code, '
            'admin1, locality) SELECT photo_key, project_id, analyser_id, 9, %s, %s, %s FROM photo_capture '
            'WHERE photo_key = %s',
            'CH', 'ZH', 'Sometown', key,
        )  # fmt: skip
        _sql(
            pg,
            "UPDATE analysis_ledger SET state = 'done' WHERE photo_key = %s AND kind = 'geocoder' "
            'RETURNING photo_key',
            key,
        )
        _set_policy(pg, made.project, policy)
        await _purge(made.project, policy)
        return key

    key = asyncio.run(go())

    after = state(pg, key)
    assert (after['lat'], after['lon']) == position
    assert after['taken_local'] == BY_PERSON
    places = _sql(
        pg,
        'SELECT geonames_id, locality, country_code, admin1 FROM photo_places WHERE photo_key = %s',
        key,
    )
    assert places == ([] if policy == 'drop' else [(None, None, 'CH', 'ZH')])
    if policy == 'store_coarse':
        # rounding opened no place work: the region stays the one of the exact point
        ledger = _sql(
            pg,
            "SELECT state FROM analysis_ledger WHERE photo_key = %s AND kind = 'geocoder'",
            key,
        )
        assert {r[0] for r in ledger} == {'done'}


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.parametrize(
    ('policy', 'stored'), [('drop', (None, None, None)), ('store_coarse', (38.72, -9.12, 25.0))]
)
def test_the_positions_of_objects_in_videos_follow_a_tightened_policy(
    pg: Any, policy: str, stored: tuple[float | None, ...]
) -> None:
    videos = object_world(pg, f'vtrack-{policy[:4]}')
    videos.sql(
        'UPDATE video_object_tracks SET start_lat = %s, start_lon = %s, end_lat = %s, end_lon = %s, '
        'best_lat = %s, best_lon = %s, path_m = 25 RETURNING track_no',
        LAT, LON, LAT, LON, LAT, LON,
    )  # fmt: skip
    videos.sql(
        "UPDATE library_videos SET capture = jsonb_build_object('location', jsonb_build_object("
        "'latitude', %s::float8, 'longitude', %s::float8, 'precision', 'exact')) "
        'WHERE project_id = %s RETURNING video_key',
        LAT, LON, videos.project,
    )  # fmt: skip
    _set_policy(pg, videos.project, policy)

    asyncio.run(_purge(videos.project, policy))

    rows = videos.sql(
        'SELECT best_lat, best_lon, path_m, start_lat, end_lon FROM video_object_tracks '
        'WHERE project_id = %s',
        videos.project,
    )
    assert rows
    assert {r[:3] for r in rows} == {stored}
    assert {(r[3], r[4]) for r in rows} == {stored[:2]}
    captured = videos.sql(
        "SELECT capture -> 'location' FROM library_videos WHERE project_id = %s", videos.project
    )
    rounded = {'latitude': stored[0], 'longitude': stored[1], 'precision': 'coarse'}
    assert captured
    assert [r[0] for r in captured] == [None if policy == 'drop' else rounded] * len(captured)
    others = videos.sql(
        'SELECT best_lat FROM video_object_tracks WHERE project_id = %s', videos.media.other_project
    )
    assert {r[0] for r in others} == {LAT}


@pytest.mark.db
@pytest.mark.usefixtures('pg_registry', 'job_env', 'producer', 'wakes')
def test_a_policy_saved_without_a_purge_is_purged_by_a_later_tick_once(
    pg: Any, producer: Any
) -> None:
    async def go() -> tuple[uuid.UUID, int, int, int]:
        project = await make_project()
        _sql(pg, "UPDATE projects SET status = 'active' WHERE id = %s", project)
        async with async_session_factory()() as session, project_tx(session, project):
            await settings_repo.put_settings(
                session, project, expected_revision=0, changes={'location_policy': 'drop'}
            )
        await places_tick.tick(now=7200.0)
        first = len(producer.sent())
        await places_tick.tick(now=7230.0)
        second = len(producer.sent())
        revision = _sql(pg, 'SELECT revision FROM project_settings WHERE project_id = %s', project)
        async with async_session_factory()() as session, project_tx(session, project):
            assert await location_purge.record_purged(session, project, 'drop', revision[0][0])
        _sql(pg, "DELETE FROM jobs WHERE project_id = %s AND kind = 'source_backfill'", project)
        await places_tick.tick(now=14400.0)
        return project, first, second, len(producer.sent())

    _project, first, second, last = asyncio.run(go())

    assert (first, second, last) == (1, 1, 1)
