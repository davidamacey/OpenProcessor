"""The place job and the place list against a real PostgreSQL (pending the wave run).

Every writer of an effective position opens a ``pending`` ``geocoder`` ledger row in the same
transaction; ``place_batch`` places the photos from the nearest GeoNames town within the bound under
the location policy and closes the rows; the loader upserts a data set and opens work for the
libraries; ``GET {L}/places`` counts the photos of each country, region and town.
"""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from typing import TYPE_CHECKING, Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.db.repos import library_places as repo
from src.db.repos.analysers import geocoder_analyser
from src.db.repos.photo_state import store_photo_states
from src.schemas.curation.library_browse import PlacesQuery
from src.services.library import place_list, places, places_load


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.db

VERSION = 'test-1'
TOWNS = (
    # id, name, country, admin1, admin1 name, admin2 name, lat, lon
    (1, 'Lisboa', 'PT', '14', 'Lisbon', 'Lisboa', 38.72, -9.14),
    (2, 'Porto', 'PT', '17', 'Porto', 'Porto', 41.15, -8.61),
    (3, 'Paris', 'FR', '11', 'Ile-de-France', 'Paris', 48.85, 2.35),
)


ANTARCTICA = 6697173
SPAIN = 2510769
RING = '(({x0},{y0}),({x1},{y0}),({x1},{y1}),({x0},{y1}))'


def _ring(lon0: float, lon1: float, lat0: float, lat1: float) -> str:
    return RING.format(x0=lon0, x1=lon1, y0=lat0, y1=lat1)


SHAPES = (
    # country id, code, part, ring (0 outer, 1 hole), outline
    # Antarctica: a block with a lake in it and an island in the lake, far from every town
    (ANTARCTICA, 'AQ', 0, 0, _ring(100, 120, -80, -60)),
    (ANTARCTICA, 'AQ', 0, 1, _ring(105, 110, -75, -65)),
    (ANTARCTICA, 'AQ', 1, 0, _ring(106, 108, -72, -70)),
    # a wrong country over Lisbon: the town 3 km away must still name the photo
    (SPAIN, 'ES', 0, 0, _ring(-10, -8, 38, 40)),
)


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    world = new_people_world(pg)
    world.sql('DELETE FROM geo_places')
    for gid, name, cc, a1, a1n, a2n, lat, lon in TOWNS:
        world.sql(
            'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, admin1_code, '
            'admin1_name, admin2_name, lat, lon, population, dataset_version) '
            'VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 1000, %s)',
            gid, name, name, cc, a1, a1n, a2n, lat, lon, VERSION,
        )  # fmt: skip
    world.sql('DELETE FROM geo_country_shapes')
    for country, code, part, ring, outline in SHAPES:
        world.sql(
            'INSERT INTO geo_country_shapes (country_geonames_id, country_code, part, ring, '
            'outline, dataset_version) VALUES (%s, %s, %s, %s, %s::polygon, %s)',
            country, code, part, ring, outline, VERSION,
        )  # fmt: skip
    return world


def _located(
    w: PeopleWorld, n: int, lat: float | None, lon: float | None, precision: str = 'exact'
) -> int:
    """Photo ``n`` with a capture position (or none), folded into ``photo_state``."""
    key = w.photo(n)
    w.sql(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('capture_parser', "
        "'places-test', '1', %s) ON CONFLICT DO NOTHING",
        'c' * 64,
    )
    analyser = w.sql("SELECT analyser_id FROM analysers WHERE name = 'places-test'")[0][0]
    w.sql(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, has_location, '
        'lat, lon, location_precision) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (photo_key) DO UPDATE SET '
        'lat = excluded.lat, lon = excluded.lon, has_location = excluded.has_location',
        key, w.project, analyser, 'ok', lat is not None, lat, lon, precision if lat is not None else None,
    )  # fmt: skip
    w.run(lambda s: store_photo_states(s, w.project, [key]))
    return key


def _ledger(w: PeopleWorld, key: int) -> str | None:
    rows = w.sql(
        "SELECT state FROM analysis_ledger WHERE photo_key = %s AND kind = 'geocoder'", key
    )
    return rows[0][0] if rows else None


def _place(w: PeopleWorld, key: int) -> tuple[Any, ...] | None:
    rows = w.sql(
        'SELECT geonames_id, country_code, admin1, admin2, locality FROM photo_places '
        'WHERE photo_key = %s',
        key,
    )
    return rows[0] if rows else None


def _run_batch(w: PeopleWorld, keys: list[int], policy: str) -> Any:
    async def go(session: Any) -> Any:
        analyser = await geocoder_analyser(session, VERSION)
        return await places.place_batch(
            session, w.project, keys, policy=policy, analyser_id=analyser
        )

    return w.run(go)


def test_a_position_opens_pending_work_and_no_position_opens_none(w: PeopleWorld) -> None:
    at_home, nowhere = _located(w, 1, 38.7, -9.1), _located(w, 2, None, None)
    assert (_ledger(w, at_home), _ledger(w, nowhere)) == ('pending', None)


def test_a_moved_or_removed_position_reopens_a_done_row(w: PeopleWorld) -> None:
    key = _located(w, 1, 38.7, -9.1)
    _run_batch(w, [key], 'store')
    assert _ledger(w, key) == 'done'
    _located(w, 1, 48.8, 2.3)
    assert _ledger(w, key) == 'pending'
    _run_batch(w, [key], 'store')
    _located(w, 1, None, None)
    assert _ledger(w, key) == 'pending'
    _run_batch(w, [key], 'store')
    assert (_place(w, key), _ledger(w, key)) == (None, 'done')


def test_the_nearest_town_names_the_photo_and_a_move_changes_it(w: PeopleWorld) -> None:
    lisbon, porto = _located(w, 1, 38.7, -9.1), _located(w, 2, 41.2, -8.6)
    assert _run_batch(w, [lisbon, porto], 'store') == {'placed': 2, 'cleared': 0}
    assert _place(w, lisbon) == (1, 'PT', '14', 'Lisboa', 'Lisboa')
    assert _place(w, porto) == (2, 'PT', '17', 'Porto', 'Porto')
    _located(w, 1, 48.9, 2.4)
    _run_batch(w, [lisbon], 'store')
    assert _place(w, lisbon) == (3, 'FR', '11', 'Paris', 'Paris')


def test_a_position_far_from_every_town_has_no_place(w: PeopleWorld) -> None:
    sea = _located(w, 1, 30.0, -40.0)
    assert _run_batch(w, [sea], 'store') == {'placed': 0, 'cleared': 0}
    assert (_place(w, sea), _ledger(w, sea)) == (None, 'done')


def test_a_position_far_from_every_town_is_named_by_its_country_and_no_town(
    w: PeopleWorld,
) -> None:
    ice = _located(w, 1, -62.0, 115.0)
    assert _run_batch(w, [ice], 'store') == {'placed': 1, 'cleared': 0}
    assert _place(w, ice) == (None, 'AQ', None, None, None)
    assert _ledger(w, ice) == 'done'


def test_a_lake_in_a_country_is_not_the_country_and_an_island_in_the_lake_is(
    w: PeopleWorld,
) -> None:
    lake, island = _located(w, 1, -67.0, 107.0), _located(w, 2, -71.0, 107.0)
    assert _run_batch(w, [lake, island], 'store') == {'placed': 1, 'cleared': 0}
    assert (_place(w, lake), _place(w, island)) == (None, (None, 'AQ', None, None, None))


def test_a_town_within_reach_wins_over_the_country_shape_it_lies_in(w: PeopleWorld) -> None:
    key = _located(w, 1, 38.7, -9.1)
    _run_batch(w, [key], 'store')
    assert _place(w, key) == (1, 'PT', '14', 'Lisboa', 'Lisboa')


def test_a_country_shape_is_kept_under_store_coarse_and_dropped_under_drop(
    w: PeopleWorld,
) -> None:
    ice = _located(w, 1, -62.0, 115.0)
    _run_batch(w, [ice], 'store_coarse')
    assert _place(w, ice) == (None, 'AQ', None, None, None)
    assert _run_batch(w, [ice], 'drop') == {'placed': 0, 'cleared': 1}
    assert _place(w, ice) is None


def test_the_data_set_is_the_towns_and_the_outlines_of_one_version(w: PeopleWorld) -> None:
    assert w.run(lambda s: repo.dataset_version(s)) == VERSION
    w.sql('DELETE FROM geo_country_shapes')
    assert w.run(lambda s: repo.dataset_version(s)) is None


def test_store_coarse_keeps_the_admin_levels_and_no_town(w: PeopleWorld) -> None:
    key = _located(w, 1, 38.7, -9.1)
    _run_batch(w, [key], 'store_coarse')
    assert _place(w, key) == (None, 'PT', '14', 'Lisboa', None)


def test_drop_writes_no_place_and_clears_one(w: PeopleWorld) -> None:
    key = _located(w, 1, 38.7, -9.1)
    _run_batch(w, [key], 'store')
    assert _place(w, key) is not None
    assert _run_batch(w, [key], 'drop') == {'placed': 0, 'cleared': 1}
    assert (_place(w, key), _ledger(w, key)) == (None, 'done')


def test_the_work_list_is_the_open_rows_in_key_order(w: PeopleWorld) -> None:
    keys = [_located(w, n, 38.7, -9.1) for n in (1, 2, 3)]
    _run_batch(w, [keys[1]], 'store')
    got = w.run(lambda s: repo.pending_photos(s, w.project, after=0, limit=10))
    assert got == [keys[0], keys[2]]
    after = w.run(lambda s: repo.pending_photos(s, w.project, after=keys[0], limit=1))
    assert after == [keys[2]]


def _list(w: PeopleWorld, **query: Any) -> Any:
    return w.run(lambda s: place_list.places(s, w.project, PlacesQuery(**query)))


def test_the_place_lists_count_each_level_and_page_by_cursor(w: PeopleWorld) -> None:
    keys = [_located(w, n, la, lo) for n, (la, lo) in enumerate(
        [(38.7, -9.1), (38.8, -9.2), (41.2, -8.6), (48.9, 2.4)], 1
    )]  # fmt: skip
    _run_batch(w, keys, 'store')
    countries = _list(w, level='country')
    assert [(p.key, p.name, p.photo_count) for p in countries.places] == [
        ('country:PT', 'Portugal', 3),
        ('country:FR', 'France', 1),
    ]
    assert countries.total == 2
    assert all(p.cover_url and '/images/' in p.cover_url for p in countries.places)
    regions = _list(w, level='admin1', parent='country:PT')
    assert [(p.key, p.name, p.photo_count) for p in regions.places] == [
        ('admin1:PT.14', 'Lisbon', 2),
        ('admin1:PT.17', 'Porto', 1),
    ]
    towns = _list(w, level='locality', parent='admin1:PT.14')
    assert [(p.key, p.name, p.photo_count) for p in towns.places] == [('locality:1', 'Lisboa', 2)]
    first = _list(w, level='country', limit=1)
    assert [p.key for p in first.places] == ['country:PT']
    assert first.next_cursor
    second = _list(w, level='country', limit=1, cursor=first.next_cursor)
    assert [p.key for p in second.places] == ['country:FR']
    assert second.next_cursor is None


def _make_video(w: PeopleWorld, key: int, *, analysed: bool) -> None:
    w.sql("UPDATE photos SET media_kind = 'video' WHERE photo_key = %s", key)
    w.sql("UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", key)
    w.sql(
        'INSERT INTO library_videos (project_id, photo_key, content_key, path, size_bytes, '
        "source_state, analysed_at) VALUES (%s, %s, %s, %s, 1000, 'present', "
        "CASE WHEN %s THEN now() END)",
        w.project, key, f'v{key}', f'source/clips/{key}.mov', analysed,
    )  # fmt: skip


def _image_id(w: PeopleWorld, key: int) -> str:
    return w.sql("SELECT replace(image_id::text, '-', '') FROM photos WHERE photo_key = %s", key)[
        0
    ][0]


def _country(w: PeopleWorld, key: str) -> Any:
    return next(p for p in _list(w, level='country').places if p.key == key)


def test_a_cover_is_never_a_video_that_has_no_poster(w: PeopleWorld) -> None:
    still, queued, only_video = (_located(w, n, la, lo) for n, (la, lo) in enumerate(
        [(38.7, -9.1), (38.8, -9.2), (48.9, 2.4)], 1
    ))  # fmt: skip
    _run_batch(w, [still, queued, only_video], 'store')
    _make_video(w, queued, analysed=False)  # the newest photo of the country, with no poster
    _make_video(w, only_video, analysed=False)
    assert _image_id(w, still) in _country(w, 'country:PT').cover_url
    assert _country(w, 'country:FR').cover_url is None
    w.sql('UPDATE library_videos SET analysed_at = now() WHERE photo_key = %s', only_video)
    assert _image_id(w, only_video) in _country(w, 'country:FR').cover_url


def test_a_filter_narrows_the_counts_and_a_wrong_parent_is_refused(w: PeopleWorld) -> None:
    keys = [_located(w, 1, 38.7, -9.1), _located(w, 2, 48.9, 2.4)]
    _run_batch(w, keys, 'store')
    only_france = _list(w, level='country', place=['country:FR'])
    assert [p.key for p in only_france.places] == ['country:FR']
    with pytest.raises(ValueError, match='no parent'):
        _list(w, level='country', parent='country:PT')
    with pytest.raises(ValueError, match='drilled into'):
        _list(w, level='admin1', parent='admin1:PT.14')


_SPAIN_GEOJSON = json.dumps(
    {
        'type': 'MultiPolygon',
        'coordinates': [
            [
                [[-9, 36], [-3, 36], [-3, 43], [-9, 43], [-9, 36]],
                [[-7, 38], [-5, 38], [-5, 40], [-7, 40], [-7, 38]],
            ],
            [[[-18, 27], [-16, 27], [-16, 29], [-18, 29], [-18, 27]]],
        ],
    },
    separators=(',', ':'),
)
SHAPE_LINES = ('geoNameId\tgeoJSON', f'{SPAIN}\t{_SPAIN_GEOJSON}')


CURATED_FILE = 'curated_aliases.json'


def _country_info(*pairs: tuple[str, int]) -> str:
    """``countryInfo.txt``: ISO code in column 0, the country's geonameid in column 16."""
    rows = []
    for iso, gid in pairs:
        columns = [''] * 19
        columns[0], columns[4], columns[16] = iso, f'Country {iso}', str(gid)
        rows.append('\t'.join(columns))
    return '# comment\n#ISO\tISO3\n' + '\n'.join(rows) + '\n'


def _data_set(directory: Path, rows: list[str], shapes: tuple[str, ...] = SHAPE_LINES) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('cities500.txt', '\n'.join(rows) + '\n')
    (directory / 'cities500.zip').write_bytes(buffer.getvalue())
    (directory / 'admin1CodesASCII.txt').write_text('ES.07\tMadrid\tMadrid\t3117732\n', 'utf-8')
    (directory / 'admin2Codes.txt').write_text('ES.07.M\tMadrid\tMadrid\t6355233\n', 'utf-8')
    (directory / 'countryInfo.txt').write_text(_country_info(('ES', SPAIN)), 'utf-8')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('shapes_all_low.txt', '\n'.join(shapes) + '\n')
    (directory / 'shapes_all_low.zip').write_bytes(buffer.getvalue())
    (directory / 'manifest.json').write_text(json.dumps({'dataset_version': 'test-2'}), 'utf-8')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('alternateNamesV2.txt', '')
    (directory / 'alternateNamesV2.zip').write_bytes(buffer.getvalue())
    entry = {'country': 'ES', 'admin1': '07', 'name': 'Comunidad de Madrid', 'note': 'a test name'}
    (directory / CURATED_FILE).write_text(json.dumps({'aliases': [entry]}), 'utf-8')


def _load(directory: Path) -> dict[str, int | str]:
    """Load the data set ``_data_set`` wrote, with its own curated names: the shipped file is checked against
    real GeoNames in ``test_place_aliases_load``, not against these small fixtures."""
    return asyncio.run(places_load.load(directory, curated=directory / CURATED_FILE))


def _city(gid: int, name: str, lat: str, lon: str, cc: str = 'ES') -> str:
    fields = [str(gid), name, name, '', lat, lon, 'P', 'PPL', cc, '', '07', 'M', '', '', '5000']
    return '\t'.join([*fields, '', '', 'Europe/Madrid', '2024-01-01'])


def test_the_loader_replaces_the_data_set_and_reopens_done_work(
    w: PeopleWorld, tmp_path: Path
) -> None:
    key = _located(w, 1, 38.7123, -9.1234)
    # rounded to the 0.01 degree grid by the policy: its place came from the exact point and is kept
    rounded = _located(w, 2, 38.71, -9.12, 'coarse')
    # exact, and on that grid by chance: one near a town, one far from every town and known by its country
    on_grid, no_town = _located(w, 3, 38.73, -9.15), _located(w, 4, -62.0, 101.0)
    _run_batch(w, [key, on_grid, no_town], 'store')
    _run_batch(w, [rounded], 'store_coarse')
    keys = (key, rounded, on_grid, no_town)
    assert {_ledger(w, k) for k in keys} == {'done'}
    assert all(_place(w, k) for k in keys)
    _data_set(tmp_path, [_city(10, 'Madrid', '40.4165', '-3.7026')])
    done = _load(tmp_path)
    assert (done['version'], done['loaded'], done['removed']) == (
        'test-2+sections-of-no-town-out+districts-up',
        1,
        len(TOWNS),
    )
    assert done['rings'] == 3
    assert done['aliases'] == 1
    assert int(done['opened']) >= 1
    assert w.sql(
        'SELECT country_geonames_id, country_code, part, ring, dataset_version '
        'FROM geo_country_shapes ORDER BY part, ring'
    ) == [
        (SPAIN, 'ES', 0, 0, 'test-2+sections-of-no-town-out+districts-up'),
        (SPAIN, 'ES', 0, 1, 'test-2+sections-of-no-town-out+districts-up'),
        (SPAIN, 'ES', 1, 0, 'test-2+sections-of-no-town-out+districts-up'),
    ]
    assert w.sql(
        'SELECT outline @> point(-8, 37), outline @> point(-6, 39) FROM geo_country_shapes '
        'WHERE part = 0 AND ring = 0'
    ) == [(True, True)]
    assert w.sql('SELECT geonames_id, admin1_name, admin2_name FROM geo_places') == [
        (10, 'Madrid', 'Madrid')
    ]
    assert [_ledger(w, k) for k in keys] == ['pending', 'done', 'pending', 'pending']


def test_a_malformed_shape_file_is_refused_before_anything_is_written(
    w: PeopleWorld, tmp_path: Path
) -> None:
    _data_set(tmp_path, [_city(10, 'Madrid', '40.4165', '-3.7026')], ('geoNameId\tgeoJSON', '1\tx'))
    with pytest.raises(places_load.PlaceDataError, match='shapes_all_low'):
        _load(tmp_path)
    assert w.sql('SELECT count(*) FROM geo_places') == [(len(TOWNS),)]
    assert w.sql('SELECT count(*) FROM geo_country_shapes') == [(len(SHAPES),)]


def test_a_malformed_data_file_is_refused_before_anything_is_written(
    w: PeopleWorld, tmp_path: Path
) -> None:
    _data_set(tmp_path, ['1\ttoo\tshort'])
    with pytest.raises(places_load.PlaceDataError, match='19'):
        _load(tmp_path)
    assert w.sql('SELECT count(*) FROM geo_places') == [(len(TOWNS),)]


def test_the_bench_lookup_names_the_country_the_job_would(w: PeopleWorld) -> None:
    import psycopg

    from scripts.bench import library_eval_places as bench

    labels = [(38.7, -9.1, 'PT'), (48.9, 2.4, 'FR'), (30.0, -40.0, 'PT'), (-62.0, 115.0, 'AQ')]
    with psycopg.connect(w.pg.conninfo('super'), autocommit=True) as conn:
        assert bench.lookup(conn, labels) == ['PT', 'FR', None, 'AQ']


REAL_FR = (
    # geonameId, name, lat, lon, feature code, admin1, admin2, admin3, admin4, population: rows of GeoNames cities500
    (2988507, 'Paris', '48.85341', '2.3488', 'PPLC', '11', '75', '751', '75056', '2138551'),
    (2973189, 'Paris 03 Temple', '48.8637', '2.3615', 'PPL', '11', '75', '751', '75056', '32179'),
    (3013131, 'Paris 04 Hôtel-de-Ville', '48.8601', '2.3507', 'PPL', '11', '75', '751', '75056', '27332'),
    (2988394, 'Paris 16 Passy', '48.8637', '2.2769', 'PPL', '11', '75', '751', '75056', '159386'),
    (2990611, 'Neuilly-sur-Seine', '48.8846', '2.26965', 'PPL', '11', '92', '922', '92051', '61300'),
    (2995469, 'Marseille', '43.29695', '5.38107', 'PPLA', '93', '13', '133', '13055', '877215'),
    (7284883, 'Marseille 02', '43.29664', '5.37034', 'PPLA5', '93', '13', '133', '13055', '25779'),
    (7284884, 'Marseille 03', '43.30257', '5.37583', 'PPLA5', '93', '13', '133', '13055', '45414'),
)  # fmt: skip


def _real_city(row: tuple[object, ...]) -> str:
    gid, name, lat, lon, code, a1, a2, a3, a4, population = map(str, row)
    fields = [gid, name, name, '', lat, lon, 'P', code, 'FR', '', a1, a2, a3, a4, population]
    return '\t'.join([*fields, '', '', 'Europe/Paris', '2026-03-30'])


def test_a_photo_in_a_district_is_held_by_its_city_and_the_city_is_listed(
    w: PeopleWorld, tmp_path: Path
) -> None:
    """GeoNames files Paris's arrondissements as ``PPL`` and Marseille's as ``PPLA5``: the nearest row of a photo in a
    city is a district, which held the photo and left the city out of every level of the place list."""
    _data_set(tmp_path, [_real_city(r) for r in REAL_FR])
    _load(tmp_path)
    assert w.sql(
        'SELECT geonames_id, parent_geonames_id FROM geo_places ORDER BY geonames_id'
    ) == [
        (2973189, 2988507), (2988394, 2988507), (2988507, None), (2990611, None),
        (2995469, None), (3013131, 2988507), (7284883, 2995469), (7284884, 2995469),
    ]  # fmt: skip
    temple = _located(w, 1, 48.8640, 2.3610)
    passy = _located(w, 2, 48.8630, 2.2780)
    hotel_de_ville = _located(w, 3, 48.8598, 2.3512)
    marseille = _located(w, 4, 43.2970, 5.3700)
    suburb = _located(w, 5, 48.8850, 2.2700)
    _run_batch(w, [temple, passy, hotel_de_ville, marseille, suburb], 'store')
    for key in (temple, passy, hotel_de_ville):
        assert _place(w, key) == (2988507, 'FR', '11', None, 'Paris')
    assert _place(w, marseille) == (2995469, 'FR', '93', None, 'Marseille')
    assert _place(w, suburb) == (2990611, 'FR', '11', None, 'Neuilly-sur-Seine')
    towns = _list(w, level='locality', parent='admin1:FR.11')
    assert [(p.key, p.name, p.photo_count) for p in towns.places] == [
        ('locality:2988507', 'Paris', 3),
        ('locality:2990611', 'Neuilly-sur-Seine', 1),
    ]


def test_a_second_load_of_the_same_data_set_rewrites_no_town(
    w: PeopleWorld, tmp_path: Path
) -> None:
    """The upsert's ``WHERE ... IS DISTINCT FROM`` guard: a town that already equals the file keeps its
    tuple (``xmin`` is the writing transaction), a town the file changes is updated."""
    _data_set(
        tmp_path, [_city(10, 'Madrid', '40.4165', '-3.7026'), _city(11, 'Getafe', '40.3', '-3.7')]
    )
    _load(tmp_path)
    before = w.sql('SELECT geonames_id, xmin::text FROM geo_places ORDER BY geonames_id')
    _load(tmp_path)
    assert w.sql('SELECT geonames_id, xmin::text FROM geo_places ORDER BY geonames_id') == before

    _data_set(
        tmp_path, [_city(10, 'Madrid', '40.4165', '-3.7026'), _city(11, 'Getafe', '40.31', '-3.7')]
    )
    _load(tmp_path)
    after = dict(w.sql('SELECT geonames_id, xmin::text FROM geo_places ORDER BY geonames_id'))
    assert after[10] == dict(before)[10]
    assert after[11] != dict(before)[11]
