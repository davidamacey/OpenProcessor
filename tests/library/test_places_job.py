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
from src.schemas.curation.library_organise import PlacesQuery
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
    return world


def _located(w: PeopleWorld, n: int, lat: float | None, lon: float | None) -> int:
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
        'lat, lon) VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (photo_key) DO UPDATE SET '
        'lat = excluded.lat, lon = excluded.lon, has_location = excluded.has_location',
        key, w.project, analyser, 'ok', lat is not None, lat, lon,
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


def test_a_filter_narrows_the_counts_and_a_wrong_parent_is_refused(w: PeopleWorld) -> None:
    keys = [_located(w, 1, 38.7, -9.1), _located(w, 2, 48.9, 2.4)]
    _run_batch(w, keys, 'store')
    only_france = _list(w, level='country', place=['country:FR'])
    assert [p.key for p in only_france.places] == ['country:FR']
    with pytest.raises(ValueError, match='no parent'):
        _list(w, level='country', parent='country:PT')
    with pytest.raises(ValueError, match='drilled into'):
        _list(w, level='admin1', parent='admin1:PT.14')


def _data_set(directory: Path, rows: list[str]) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('cities500.txt', '\n'.join(rows) + '\n')
    (directory / 'cities500.zip').write_bytes(buffer.getvalue())
    (directory / 'admin1CodesASCII.txt').write_text('ES.07\tMadrid\tMadrid\t3117732\n', 'utf-8')
    (directory / 'admin2Codes.txt').write_text('ES.07.M\tMadrid\tMadrid\t6355233\n', 'utf-8')
    (directory / 'manifest.json').write_text(json.dumps({'dataset_version': 'test-2'}), 'utf-8')


def _city(gid: int, name: str, lat: str, lon: str, cc: str = 'ES') -> str:
    fields = [str(gid), name, name, '', lat, lon, 'P', 'PPL', cc, '', '07', 'M', '', '', '5000']
    return '\t'.join([*fields, '', '', 'Europe/Madrid', '2024-01-01'])


def test_the_loader_replaces_the_data_set_and_reopens_done_work(
    w: PeopleWorld, tmp_path: Path
) -> None:
    key = _located(w, 1, 38.7, -9.1)
    _run_batch(w, [key], 'store')
    assert _ledger(w, key) == 'done'
    _data_set(tmp_path, [_city(10, 'Madrid', '40.4165', '-3.7026')])
    done = asyncio.run(places_load.load(tmp_path))
    assert (done['version'], done['loaded'], done['removed']) == ('test-2', 1, len(TOWNS))
    assert int(done['opened']) >= 1
    assert w.sql('SELECT geonames_id, admin1_name, admin2_name FROM geo_places') == [
        (10, 'Madrid', 'Madrid')
    ]
    assert _ledger(w, key) == 'pending'


def test_a_malformed_data_file_is_refused_before_anything_is_written(
    w: PeopleWorld, tmp_path: Path
) -> None:
    _data_set(tmp_path, ['1\ttoo\tshort'])
    with pytest.raises(places_load.PlaceDataError, match='19'):
        asyncio.run(places_load.load(tmp_path))
    assert w.sql('SELECT count(*) FROM geo_places') == [(len(TOWNS),)]


def test_the_bench_lookup_names_the_country_the_job_would(w: PeopleWorld) -> None:
    import psycopg

    from scripts.bench import library_eval_places as bench

    labels = [(38.7, -9.1, 'PT'), (48.9, 2.4, 'FR'), (30.0, -40.0, 'PT')]
    with psycopg.connect(w.pg.conninfo('super'), autocommit=True) as conn:
        assert bench.lookup(conn, labels) == ['PT', 'FR', None]
