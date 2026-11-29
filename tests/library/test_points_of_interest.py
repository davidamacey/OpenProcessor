"""Points of interest (lane L-PL): the data set's manifest and rows, the fetch, the place line words.

Offline tests: no network, no database. The database tests (the nearest point, the policies, a re-run, a new
data set version, the install job) are the ``db`` tests at the end of this file, pending the wave run.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest
from library import test_places_job as places_world

from scripts.datasets._common import FetchError
from scripts.library import fetch_points
from src.db.repos import library_places as places_repo
from src.db.repos.analysers import geocoder_analyser
from src.domain import points_of_interest as poi
from src.services.library import places, points_load


if TYPE_CHECKING:
    from pathlib import Path

    from db._library_people_seed import PeopleWorld

HEADER = 'name,kind,lat,lon,country\n'
ROWS = (
    'Café Central,historic_site,48.2104,16.3655,AT\n'
    '"Parc, Monceau",park,48.8796,2.3089,FR\n'
    'Louvre Museum,art_museum,48.8606,2.3376,FR\n'
    'Gare du Nord,train_station,48.8809,2.3553,FR\n'
    'Nowhere Hut,mountain,-75.0,120.0,\n'
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest(data: bytes, rows: int = 5, **over: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        'dataset_version': 'overture-2026-11-18.0',
        'release': '2026-11-18.0',
        'source': 'Overture Maps Foundation',
        'theme': 'places',
        'licences': ['CDLA-Permissive-2.0', 'Apache-2.0', 'CC0-1.0'],
        'rows': rows,
        'data_file': 'points-2026-11-18.0.csv.gz',
        'notice_file': 'NOTICE.txt',
        'files': {
            'points-2026-11-18.0.csv.gz': {'sha256': _sha(data)},
            'NOTICE.txt': {'sha256': _sha(b'notice')},
        },
    }
    return {**body, **over}


def rows_of(text: str, version: str = 'overture-2026-11-18.0', countries: Any = None):
    counts = points_load.Counts()
    out = list(
        points_load.parse_rows(iter(text.splitlines(keepends=True)), version, countries, counts)
    )
    return out, counts


def test_every_row_of_the_file_becomes_a_numbered_point() -> None:
    out, counts = rows_of(HEADER + ROWS)
    assert counts.read == 5
    assert [r[0] for r in out] == [1, 2, 3, 4, 5]
    assert out[1][1:5] == ('Parc, Monceau', 'park', 48.8796, 2.3089)
    assert out[2][2] == 'art_museum'


def test_a_country_subset_keeps_only_those_countries_and_still_counts_the_file() -> None:
    out, counts = rows_of(HEADER + ROWS, 'overture-2026-11-18.0:FR', ('FR',))
    assert [r[1] for r in out] == ['Parc, Monceau', 'Louvre Museum', 'Gare du Nord']
    assert [r[0] for r in out] == [1, 2, 3]
    assert counts.read == 5


@pytest.mark.parametrize(
    ('row', 'why'),
    [
        ('X,petrol_station,1,1,FR\n', 'not a landmark class'),
        ('X,park,91,1,FR\n', 'no valid position'),
        ('X,park,nan,1,FR\n', 'no valid position'),
        ('X,park,1,181,FR\n', 'no valid position'),
        (',park,1,1,FR\n', 'no usable name'),
        ('X,park,1,1,France\n', 'not an ISO code'),
        ('X,park,1,1\n', 'columns'),
        ('X,park,abc,1,FR\n', 'could not convert'),
    ],
)
def test_a_bad_row_refuses_the_whole_file(row: str, why: str) -> None:
    with pytest.raises(poi.PointsDataError, match=why):
        rows_of(HEADER + ROWS + row)


def test_a_file_with_another_header_is_refused() -> None:
    with pytest.raises(poi.PointsDataError, match='header'):
        rows_of('name,kind\nX,park\n')


def test_the_landmark_rule_takes_the_listed_classes_and_the_two_suffixes() -> None:
    assert all(
        poi.is_landmark(k) for k in ('park', 'art_museum', 'hindu_place_of_worship', 'castle')
    )
    assert not any(poi.is_landmark(k) for k in ('restaurant', 'barber', 'museum_shop'))


def test_a_manifest_with_an_odbl_licence_is_refused() -> None:
    bad = manifest(b'x', licences=['CDLA-Permissive-2.0', 'ODbL-1.0'])
    with pytest.raises(poi.PointsDataError, match='licences'):
        poi.parse_manifest(bad)


@pytest.mark.parametrize(
    'over',
    [
        {'source': 'OpenStreetMap contributors'},
        {'dataset_version': 'geonames-2026-11-18'},
        {'licences': []},
        {'rows': 0},
        {'rows': poi.MAX_ROWS + 1},
        {'notice_file': 'MISSING.txt'},
    ],
)
def test_a_manifest_that_is_not_the_adopted_data_set_is_refused(over: dict[str, Any]) -> None:
    with pytest.raises(poi.PointsDataError):
        poi.parse_manifest(manifest(b'x', **over))


def test_the_version_names_the_release_and_the_country_subset() -> None:
    assert poi.version_of('2026-11-18.0', None) == 'overture-2026-11-18.0'
    version = poi.version_of('2026-11-18.0', ('FR', 'AT', 'FR'))
    assert version == 'overture-2026-11-18.0:AT,FR'
    assert poi.countries_of(version) == ('AT', 'FR')
    assert poi.countries_of('overture-2026-11-18.0') is None
    with pytest.raises(ValueError, match='not an Overture'):
        poi.release_of('overture-latest')


def test_the_analyser_version_changes_with_either_data_set() -> None:
    assert poi.analysed_version('geonames-1', None) == 'geonames-1'
    assert poi.analysed_version('geonames-1', 'overture-a') != poi.analysed_version(
        'geonames-1', 'overture-b'
    )
    assert poi.analysed_version('geonames-2', 'overture-a') != poi.analysed_version(
        'geonames-1', 'overture-a'
    )


def _written(directory: Path, rows: str = HEADER + ROWS) -> poi.Manifest:
    data = gzip.compress(rows.encode())
    (directory / 'points-2026-11-18.0.csv.gz').write_bytes(data)
    (directory / 'NOTICE.txt').write_bytes(b'notice')
    (directory / 'manifest.json').write_text(json.dumps(manifest(data)), encoding='utf-8')
    return points_load.read_manifest(directory)


def test_the_loader_reads_the_manifest_and_refuses_a_file_that_is_not_the_manifests(
    tmp_path: Path,
) -> None:
    found = _written(tmp_path)
    assert asyncio.run(points_load._verified(tmp_path, found)) == tmp_path / found.data_file
    (tmp_path / found.data_file).write_bytes(gzip.compress(b'tampered'))
    with pytest.raises(poi.PointsDataError, match='SHA-256'):
        asyncio.run(points_load._verified(tmp_path, found))


def test_a_gzip_file_streams_through_the_parser(tmp_path: Path) -> None:
    found = _written(tmp_path)
    counts = points_load.Counts()
    rows = list(
        points_load.parse_rows(
            points_load._lines(tmp_path / found.data_file), found.dataset_version, None, counts
        )
    )
    assert len(rows) == 5


def test_one_endless_line_is_refused_before_it_fills_memory(tmp_path: Path) -> None:
    path = tmp_path / 'bomb.csv.gz'
    path.write_bytes(gzip.compress(HEADER.encode() + b'x' * 100_000))
    with pytest.raises(poi.PointsDataError, match='longer than a row'):
        list(points_load._lines(path))


class Downloads:
    """A stand-in for ``download``: serves the published files of one release from memory."""

    def __init__(self, data: bytes, **over: Any) -> None:
        self.files = {
            'points-2026-11-18.manifest.json': json.dumps(manifest(data, **over)).encode(),
            'points-2026-11-18.0.csv.gz': data,
            'NOTICE.txt': b'notice',
        }
        self.asked: list[str] = []

    def __call__(self, url: str, dest: Path, **_kw: object) -> Path:
        self.asked.append(url)
        name = url.rsplit('/', 1)[1].replace('2026-11-18.0.manifest', '2026-11-18.manifest')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.files[name])
        return dest


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Downloads:
    data = gzip.compress((HEADER + ROWS).encode() * 40)
    served = Downloads(data)
    monkeypatch.setattr(fetch_points, 'download', served)
    monkeypatch.setattr(fetch_points, 'MIN_DATA_BYTES', 10)
    return served


def test_the_fetch_writes_the_files_and_a_manifest_the_loader_accepts(
    served: Downloads, tmp_path: Path
) -> None:
    out = tmp_path / 'points'
    assert fetch_points.main(['--out', str(out), '--base-url', 'https://example.org/p/']) == 0
    found = points_load.read_manifest(out)
    assert found.dataset_version == 'overture-2026-11-18.0'
    assert found.licences == ('Apache-2.0', 'CC0-1.0', 'CDLA-Permissive-2.0')
    assert (out / 'NOTICE.txt').read_bytes() == b'notice'
    assert not (out / 'remote-manifest.json').exists()
    assert all(u.startswith('https://example.org/p/') for u in served.asked)


def test_the_fetch_records_a_country_subset_in_the_version(
    served: Downloads, tmp_path: Path
) -> None:
    out = tmp_path / 'points'
    fetch_points.main(
        ['--out', str(out), '--countries', 'fr, at', '--base-url', 'https://example.org/p']
    )
    assert points_load.read_manifest(out).dataset_version == 'overture-2026-11-18.0:AT,FR'


def test_the_fetch_refuses_a_bad_country_code(served: Downloads, tmp_path: Path) -> None:
    with pytest.raises(FetchError, match='ISO'):
        fetch_points.main(['--out', str(tmp_path / 'p'), '--countries', 'FRA'])


def test_the_fetch_refuses_a_published_manifest_with_a_share_alike_licence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served = Downloads(b'x' * 50, licences=['ODbL-1.0'])
    monkeypatch.setattr(fetch_points, 'download', served)
    with pytest.raises(FetchError, match='refused'):
        fetch_points.main(['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'])
    assert not any(u.endswith('.csv.gz') for u in served.asked)


def test_the_fetch_refuses_a_data_file_that_is_not_the_manifests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served = Downloads(gzip.compress(b'x' * 50))
    served.files['points-2026-11-18.0.csv.gz'] = b'y' * 5000
    monkeypatch.setattr(fetch_points, 'download', served)
    monkeypatch.setattr(fetch_points, 'MIN_DATA_BYTES', 10)
    with pytest.raises(FetchError, match='SHA-256'):
        fetch_points.main(['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'])


# --- the place job and the loader against PostgreSQL (``db``: pending the wave run) -----------------------

w = places_world.w
_ledger, _located, _place = places_world._ledger, places_world._located, places_world._place
TOWN_VERSION = 'test-1'
POINT_VERSION = 'overture-2026-11-18.0'
LOUVRE = (7, 'Louvre Museum', 'art_museum', 48.8606, 2.3376)


def _put_points(w: PeopleWorld, version: str, *points: tuple[int, str, str, float, float]) -> None:
    w.sql('DELETE FROM geo_points')
    for point_id, name, kind, lat, lon in points:
        w.sql(
            'INSERT INTO geo_points (point_id, name, kind, lat, lon, dataset_version) '
            'VALUES (%s, %s, %s, %s, %s, %s)',
            point_id, name, kind, lat, lon, version,
        )  # fmt: skip


def _batch(w: PeopleWorld, keys: list[int], policy: str, points_version: str | None) -> Any:
    async def go(session: Any) -> Any:
        analyser = await geocoder_analyser(
            session, poi.analysed_version(TOWN_VERSION, points_version)
        )
        return await places.place_batch(
            session,
            w.project,
            keys,
            policy=policy,
            analyser_id=analyser,
            points_loaded=points_version is not None,
        )

    return w.run(go)


def _point_id(w: PeopleWorld, key: int) -> int | None:
    rows = w.sql('SELECT point_id FROM photo_places WHERE photo_key = %s', key)
    return rows[0][0] if rows else None


def _data_set(directory: Path, rows: str, version: str = POINT_VERSION) -> None:
    data = gzip.compress((HEADER + rows).encode())
    (directory / 'points.csv.gz').write_bytes(data)
    (directory / 'NOTICE.txt').write_bytes(b'notice')
    body = manifest(
        data,
        rows=len(rows.splitlines()),
        dataset_version=version,
        data_file='points.csv.gz',
        files={'points.csv.gz': {'sha256': _sha(data)}, 'NOTICE.txt': {'sha256': _sha(b'notice')}},
    )
    (directory / 'manifest.json').write_text(json.dumps(body), encoding='utf-8')


@pytest.mark.db
def test_a_photo_within_100_metres_of_a_landmark_names_it_and_one_beyond_does_not(w) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    near = _located(w, 1, 48.8610, 2.3380)  # about 55 m
    far = _located(w, 2, 48.8620, 2.3400)  # about 270 m
    _batch(w, [near, far], 'store', POINT_VERSION)
    assert (_point_id(w, near), _point_id(w, far)) == (7, None)
    assert _place(w, near) is not None
    assert _place(w, far) is not None


@pytest.mark.db
def test_the_distance_bound_is_exact_in_metres_not_degrees(w) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    # 0.0013 degrees of latitude is 144 m, 0.0008 is 89 m
    over, under = (
        _located(w, 1, LOUVRE[3] + 0.0013, LOUVRE[4]),
        _located(w, 2, LOUVRE[3] + 0.0008, LOUVRE[4]),
    )
    _batch(w, [over, under], 'store', POINT_VERSION)
    assert (_point_id(w, over), _point_id(w, under)) == (None, 7)


@pytest.mark.db
def test_store_coarse_stores_no_landmark_and_drop_stores_no_place(w) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    coarse, dropped = _located(w, 1, 48.8610, 2.3380), _located(w, 2, 48.8610, 2.3380)
    _batch(w, [coarse], 'store_coarse', POINT_VERSION)
    _batch(w, [dropped], 'drop', POINT_VERSION)
    assert _point_id(w, coarse) is None
    assert _place(w, coarse) is not None
    assert _place(w, dropped) is None


@pytest.mark.db
def test_a_second_run_changes_nothing(w) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    key = _located(w, 1, 48.8610, 2.3380)
    _batch(w, [key], 'store', POINT_VERSION)
    first = w.sql('SELECT point_id, locality, geonames_id FROM photo_places')
    _batch(w, [key], 'store', POINT_VERSION)
    assert w.sql('SELECT point_id, locality, geonames_id FROM photo_places') == first
    assert first[0][0] == 7


@pytest.mark.db
def test_a_new_data_set_version_replaces_the_points_and_a_policy_change_removes_them(w) -> None:
    key = _located(w, 1, 48.8610, 2.3380)
    _put_points(w, POINT_VERSION, LOUVRE)
    _batch(w, [key], 'store', POINT_VERSION)
    assert _point_id(w, key) == 7
    _put_points(w, 'overture-2026-12-16.0', (3, 'Pyramide du Louvre', 'monument', 48.8610, 2.3381))
    _batch(w, [key], 'store', 'overture-2026-12-16.0')
    assert _point_id(w, key) == 3
    _put_points(w, 'overture-2027-01-20.0', (9, 'Far away', 'park', 10.0, 10.0))
    _batch(w, [key], 'store', 'overture-2027-01-20.0')
    assert _point_id(w, key) is None
    _batch(w, [key], 'store_coarse', 'overture-2027-01-20.0')
    assert _point_id(w, key) is None


@pytest.mark.db
def test_loading_a_data_set_replaces_the_points_and_reopens_the_places_of_every_library(
    w, tmp_path: Path
) -> None:
    key = _located(w, 1, 48.8610, 2.3380)
    _batch(w, [key], 'store', None)
    assert _ledger(w, key) == 'done'
    _data_set(
        tmp_path,
        'Louvre Museum,art_museum,48.8606,2.3376,FR\nPyramide,monument,48.8610,2.3381,FR\n',
    )
    done = asyncio.run(points_load.load(tmp_path))
    assert (done['version'], done['loaded']) == (POINT_VERSION, 2)
    assert w.sql('SELECT point_id, name FROM geo_points ORDER BY point_id') == [
        (1, 'Louvre Museum'),
        (2, 'Pyramide'),
    ]
    assert _ledger(w, key) == 'pending'


@pytest.mark.db
def test_a_file_with_a_wrong_row_count_leaves_the_loaded_set_in_place(w, tmp_path: Path) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    _data_set(tmp_path, 'Pyramide,monument,48.8610,2.3381,FR\n')
    manifest_path = tmp_path / 'manifest.json'
    body = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest_path.write_text(json.dumps({**body, 'rows': 5}), encoding='utf-8')
    with pytest.raises(poi.PointsDataError, match='manifest says 5'):
        asyncio.run(points_load.load(tmp_path))
    assert w.sql('SELECT point_id FROM geo_points') == [(7,)]


@pytest.mark.db
def test_a_country_subset_loads_only_those_countries(w, tmp_path: Path) -> None:
    _data_set(
        tmp_path,
        'Louvre Museum,art_museum,48.8606,2.3376,FR\nCafé Central,historic_site,48.2104,16.3655,AT\n',
        POINT_VERSION + ':AT',
    )
    done = asyncio.run(points_load.load(tmp_path))
    assert done['loaded'] == 1
    assert w.sql('SELECT name, dataset_version FROM geo_points') == [
        ('Café Central', POINT_VERSION + ':AT')
    ]


def test_the_nearest_point_statement_has_one_bound_per_input() -> None:
    assert set(places_repo.NEAREST_POINT._bindparams) == {'keys', 'lats', 'lons', 'max_m'}


def _near(**over: Any) -> places_repo.NearestPoint:
    return places_repo.NearestPoint(
        **{'point_id': 7, 'name': 'Louvre Museum', 'kind': 'art_museum', 'metres': 55.0, **over}
    )


def _town() -> places_repo.NearestPlace:
    return places_repo.NearestPlace(1, 'Paris', 'FR', '11', 'Paris', 2.0)


def test_only_the_store_policy_keeps_the_landmark_and_a_drop_keeps_nothing() -> None:
    kept = places.place_row(7, 9, _town(), 'store', point=_near())
    assert kept is not None
    assert kept['point_id'] == 7
    coarse = places.place_row(7, 9, _town(), 'store_coarse', point=_near())
    assert coarse is not None
    assert coarse['point_id'] is None
    assert places.place_row(7, 9, _town(), 'drop', point=_near()) is None


def test_a_landmark_far_from_every_town_still_names_a_photo_under_store() -> None:
    row = places.place_row(7, 9, None, 'store', country='AQ', point=_near(name='Station'))
    assert row is not None
    assert (row['country_code'], row['point_id']) == ('AQ', 7)
    quiet = places.place_row(7, 9, None, 'store_coarse', country='AQ', point=_near())
    assert quiet is not None
    assert quiet['point_id'] is None
