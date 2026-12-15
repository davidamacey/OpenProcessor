"""Points of interest (lane L-PL): the data set's manifest and rows, the fetch, the place line words.

Offline tests: no network, no database. The database tests (the nearest point, the policies, a re-run, a new
data set version, the install job) are the ``db`` tests at the end of this file, pending the wave run.
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import hashlib
import io
import json
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from library import test_places_job as places_world

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import LibraryScope, place as place_family
from src.db.repos import (
    library_place_reads as place_reads,
    library_places as places_repo,
    library_points as points_repo,
)
from src.db.repos.analysers import geocoder_analyser
from src.domain import points_of_interest as poi
from src.domain.job_failure import JobFailedError
from src.domain.place_keys import parse_place_key, parse_point_key, point_key
from src.schemas.curation.library_browse import PlacesQuery
from src.schemas.curation.library_points import PointsInstallRequest
from src.services import points_fetch
from src.services.library import photo_detail, place_list, places, points_job, points_load
from src.utils import http_download as common
from src.utils.http_download import FetchError, MissingUpstreamError
from tests._fake_args import fake_job_context, fake_session


if TYPE_CHECKING:
    from db._library_people_seed import PeopleWorld


def gid(n: int) -> uuid.UUID:
    """The stable id (a GERS id is a UUID, https://docs.overturemaps.org/gers/) of the test landmark ``n``."""
    return uuid.UUID(int=n)


HEADER = 'id,name,kind,lat,lon,country\n'
ROWS = (
    f'{gid(1)},Café Central,historic_site,48.2104,16.3655,AT\n'
    f'{gid(2)},"Parc, Monceau",park,48.8796,2.3089,FR\n'
    f'{gid(3)},Louvre Museum,art_museum,48.8606,2.3376,FR\n'
    f'{gid(4)},Gare du Nord,train_station,48.8809,2.3553,FR\n'
    f'{gid(5)},Nowhere Hut,mountain,-75.0,120.0,\n'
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
    assert [r[1] for r in out] == [str(gid(n)) for n in (1, 2, 3, 4, 5)]
    assert out[1][2:6] == ('Parc, Monceau', 'park', 48.8796, 2.3089)
    assert out[2][3] == 'art_museum'


def test_the_stable_id_is_the_files_own_and_survives_a_reordered_file() -> None:
    forward, _ = rows_of(HEADER + ROWS)
    backward, _ = rows_of(HEADER + ''.join(reversed(ROWS.splitlines(keepends=True))))
    assert {r[2]: r[1] for r in backward} == {r[2]: r[1] for r in forward}
    assert {r[2]: r[0] for r in backward} != {
        r[2]: r[0] for r in forward
    }  # the ordinal moves, the id does not


def test_an_id_is_stored_in_its_one_canonical_spelling() -> None:
    upper = str(gid(9)).upper()
    out, _ = rows_of(HEADER + f'{upper},Pier,pier,1,1,FR\n')
    assert out[0][1] == str(gid(9))


def test_a_country_subset_keeps_only_those_countries_and_still_counts_the_file() -> None:
    out, counts = rows_of(HEADER + ROWS, 'overture-2026-11-18.0:FR', ('FR',))
    assert [r[2] for r in out] == ['Parc, Monceau', 'Louvre Museum', 'Gare du Nord']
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
        rows_of(HEADER + ROWS + f'{gid(99)},{row}')


@pytest.mark.parametrize(
    'bad_id', ['', '08f2a008', 'not-a-uuid', f'{gid(9)}0', '{' + str(gid(9)) + '}', gid(9).hex]
)
def test_a_row_without_a_stable_id_refuses_the_whole_file(bad_id: str) -> None:
    with pytest.raises(poi.PointsDataError, match='GERS id'):
        rows_of(HEADER + ROWS + f'{bad_id},X,park,1,1,FR\n')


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
    with pytest.raises(poi.PointsDataError, match='licenses'):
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
    monkeypatch.setattr(points_fetch, 'download', served)
    monkeypatch.setattr(points_fetch, 'MIN_DATA_BYTES', 10)
    return served


def test_the_fetch_writes_the_files_and_a_manifest_the_loader_accepts(
    served: Downloads, tmp_path: Path
) -> None:
    out = tmp_path / 'points'
    assert points_fetch.main(['--out', str(out), '--base-url', 'https://example.org/p/']) == 0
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
    points_fetch.main(
        ['--out', str(out), '--countries', 'fr, at', '--base-url', 'https://example.org/p']
    )
    assert points_load.read_manifest(out).dataset_version == 'overture-2026-11-18.0:AT,FR'


def test_the_fetch_refuses_a_bad_country_code(served: Downloads, tmp_path: Path) -> None:
    with pytest.raises(FetchError, match='ISO'):
        points_fetch.main(['--out', str(tmp_path / 'p'), '--countries', 'FRA'])


def test_the_fetch_refuses_a_published_manifest_with_a_share_alike_licence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served = Downloads(b'x' * 50, licences=['ODbL-1.0'])
    monkeypatch.setattr(points_fetch, 'download', served)
    with pytest.raises(FetchError, match='refused'):
        points_fetch.main(['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'])
    assert not any(u.endswith('.csv.gz') for u in served.asked)


def test_the_fetch_refuses_a_data_file_that_is_not_the_manifests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served = Downloads(gzip.compress(b'x' * 50))
    served.files['points-2026-11-18.0.csv.gz'] = b'y' * 5000
    monkeypatch.setattr(points_fetch, 'download', served)
    monkeypatch.setattr(points_fetch, 'MIN_DATA_BYTES', 10)
    with pytest.raises(FetchError, match='SHA-256'):
        points_fetch.main(['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'])


def _gone(url: str, dest: Path, **_kw: object) -> Path:
    raise MissingUpstreamError(f'{url}: HTTP 404, the server no longer has it')


def test_an_unpublished_release_fails_closed_with_a_served_sentence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(points_fetch, 'download', _gone)
    out = tmp_path / 'p'
    with pytest.raises(FetchError) as raised:
        points_fetch.main(['--out', str(out), '--base-url', 'https://example.org/p/'])
    assert str(raised.value) == poi.NOT_PUBLISHED.format(release='2026-11-18.0')
    assert not any(out.glob('*.gz'))
    assert not (out / 'manifest.json').exists()


def test_a_data_file_that_is_gone_after_its_manifest_fails_closed_too(
    served: Downloads, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def gone_data(url: str, dest: Path, **kw: object) -> Path:
        if url.endswith('.csv.gz'):
            return _gone(url, dest)
        return served(url, dest, **kw)

    monkeypatch.setattr(points_fetch, 'download', gone_data)
    out = tmp_path / 'p'
    with pytest.raises(FetchError, match='not published'):
        points_fetch.main(['--out', str(out), '--base-url', 'https://example.org/p/'])
    assert not (out / 'manifest.json').exists()


def test_a_notice_that_does_not_match_its_checksum_is_refused_with_a_served_sentence(
    served: Downloads, tmp_path: Path
) -> None:
    served.files['NOTICE.txt'] = b'tampered notice'
    with pytest.raises(FetchError) as raised:
        points_fetch.main(['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'])
    assert str(raised.value) == poi.CHECKSUM_REFUSED


def test_a_data_file_that_does_not_match_its_checksum_says_the_served_sentence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served = Downloads(gzip.compress(b'x' * 50))
    served.files['points-2026-11-18.0.csv.gz'] = b'y' * 5000
    monkeypatch.setattr(points_fetch, 'download', served)
    monkeypatch.setattr(points_fetch, 'MIN_DATA_BYTES', 10)
    with pytest.raises(FetchError) as raised:
        points_fetch.main(['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'])
    assert str(raised.value) == poi.CHECKSUM_REFUSED


def test_the_fetch_reports_the_size_of_the_data_file_only(
    served: Downloads, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sizes: list[tuple[str, int | None]] = []

    def sized(url: str, dest: Path, **kw: Any) -> Path:
        got = served(url, dest)
        if kw.get('on_length'):
            kw['on_length'](len(got.read_bytes()))
            sizes.append((url.rsplit('/', 1)[1], len(got.read_bytes())))
        return got

    monkeypatch.setattr(points_fetch, 'download', sized)
    told: list[int | None] = []
    points_fetch.main(
        ['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'],
        on_length=told.append,
    )
    assert [name for name, _ in sizes] == ['points-2026-11-18.0.csv.gz']
    assert told == [sizes[0][1]]


class _Response:
    def __init__(self, body: bytes, headers: dict[str, str]) -> None:
        self._body = io.BytesIO(body)
        self.headers = headers

    def read(self, n: int = -1) -> bytes:
        return self._body.read(n)

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_a: object) -> None:
        return None


@pytest.mark.parametrize(('headers', 'told'), [({'Content-Length': '11'}, 11), ({}, None)])
def test_download_tells_the_content_length_the_server_sent_or_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, headers: dict[str, str], told: int | None
) -> None:
    monkeypatch.setattr(
        common.urllib.request, 'urlopen', lambda *_a, **_k: _Response(b'hello world', headers)
    )
    seen: list[int | None] = []
    common.download('https://example.org/f', tmp_path / 'f', on_length=seen.append)
    assert seen == [told]
    assert (tmp_path / 'f').read_bytes() == b'hello world'


# --- rules whose database tests are pending the wave run, pinned offline as well ------------------------


def test_the_nearest_point_statement_re_orders_the_index_candidates_by_metres_within_the_bound() -> (
    None
):
    sql = ' '.join(str(places_repo.NEAREST_POINT).split())
    assert (
        'ORDER BY point(p.lon, p.lat) <-> point(t.lon, t.lat) LIMIT '
        f'{places_repo.CANDIDATES} ) c ) x WHERE x.metres <= :max_m ORDER BY x.metres LIMIT 1'
    ) in sql
    assert poi.MAX_DISTANCE_M == 100.0


class _Calls:
    def __init__(self) -> None:
        self.max_m: list[float] = []


@pytest.fixture
def batch_world(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    calls = _Calls()

    async def lock(_session: Any, keys: list[int]) -> list[int]:
        return keys

    async def positions(_session: Any, keys: list[int]) -> dict[int, tuple[float, float]]:
        return dict.fromkeys(keys, (48.86, 2.34))

    async def nobody(*_a: Any, **_k: Any) -> dict[int, Any]:
        return {}

    async def nearest_points(
        _session: Any, located: dict[int, Any], *, max_m: float
    ) -> dict[int, Any]:
        calls.max_m.append(max_m)
        return {}

    async def nothing(*_a: Any, **_k: Any) -> int:
        return 0

    async def loaded_version(_session: Any) -> str:
        return POINT_VERSION

    monkeypatch.setattr(places.points_repo, 'loaded_version', loaded_version)
    monkeypatch.setattr(places, 'lock_photos', lock)
    monkeypatch.setattr(places, 'record_ledger', nothing)
    monkeypatch.setattr(places_repo, 'positions', positions)
    monkeypatch.setattr(places_repo, 'nearest_places', nobody)
    monkeypatch.setattr(places_repo, 'countries_at', nobody)
    monkeypatch.setattr(places_repo, 'nearest_points', nearest_points)
    monkeypatch.setattr(places_repo, 'write_places', nothing)
    monkeypatch.setattr(places_repo, 'clear_places', nothing)
    return calls


@pytest.mark.parametrize(
    ('policy', 'asked'), [('store', [100.0]), ('store_coarse', []), ('drop', [])]
)
def test_the_place_batch_asks_for_landmarks_within_100_metres_and_only_under_store(
    batch_world: _Calls, policy: str, asked: list[float]
) -> None:
    asyncio.run(
        places.place_batch(
            None, uuid.uuid4(), [1, 2], policy=policy, analyser_id=9, points_version=POINT_VERSION
        )
    )
    assert batch_world.max_m == asked


class _Tx:
    """A transaction that records whether it ended on an error (a rollback) or cleanly (a commit)."""

    def __init__(self, ended: dict[str, bool], reason: str) -> None:
        self.ended, self.reason = ended, reason

    async def __aenter__(self) -> str:
        return self.reason

    async def __aexit__(self, exc_type: Any, *_a: object) -> bool:
        self.ended[self.reason] = exc_type is None
        return False


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_a: object) -> bool:
        return False


@pytest.mark.parametrize('what', ['rows', 'empty'])
def test_a_load_that_turns_out_wrong_ends_the_replacing_transaction_on_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, what: str
) -> None:
    ended: dict[str, bool] = {}
    _data_set(tmp_path, ROWS if what == 'rows' else 'Hut,mountain,1.0,2.0,CH\n')
    if what == 'rows':
        path = tmp_path / 'manifest.json'
        path.write_text(
            json.dumps({**json.loads(path.read_text(encoding='utf-8')), 'rows': 6}),
            encoding='utf-8',
        )
    else:  # a subset that keeps nothing of the file
        path = tmp_path / 'manifest.json'
        body = json.loads(path.read_text(encoding='utf-8'))
        path.write_text(
            json.dumps({**body, 'dataset_version': POINT_VERSION + ':AT'}), encoding='utf-8'
        )

    async def replace(_tx: Any, rows: Any) -> int:
        return len([r async for r in rows])

    async def seed(*_a: Any) -> int:
        ended['seeded'] = True
        return 0

    monkeypatch.setattr(points_load, 'async_session_factory', lambda: lambda: _Session())
    monkeypatch.setattr(points_load, 'deployment_tx', lambda _s, reason: _Tx(ended, reason))
    monkeypatch.setattr(points_load.repo, 'replace_all', replace)
    monkeypatch.setattr(points_load.places_load, 'seed', seed)
    with pytest.raises(poi.PointsDataError):
        asyncio.run(points_load.load(tmp_path))
    # the old set is replaced inside one transaction that must end on the error, so the database rolls it back
    assert ended == {'replace geo_points': False}


# --- the place job and the loader against PostgreSQL (``db``: pending the wave run) -----------------------

w = places_world.w
_ledger, _located, _place = places_world._ledger, places_world._located, places_world._place
TOWN_VERSION = 'test-1'
POINT_VERSION = 'overture-2026-11-18.0'
LOUVRE = (7, gid(7), 'Louvre Museum', 'art_museum', 48.8606, 2.3376)
PYRAMIDE = (3, gid(3), 'Pyramide du Louvre', 'monument', 48.8610, 2.3381)


def _put_points(
    w: PeopleWorld, version: str, *points: tuple[int, uuid.UUID, str, str, float, float]
) -> None:
    w.sql('DELETE FROM geo_points')
    for point_id, gers, name, kind, lat, lon in points:
        w.sql(
            'INSERT INTO geo_points (point_id, gers_id, name, kind, lat, lon, dataset_version) '
            'VALUES (%s, %s, %s, %s, %s, %s, %s)',
            point_id, gers, name, kind, lat, lon, version,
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
            points_version=points_version,
        )

    return w.run(go)


def _point_id(w: PeopleWorld, key: int) -> uuid.UUID | None:
    rows = w.sql('SELECT point_gers_id FROM photo_places WHERE photo_key = %s', key)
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
    assert (_point_id(w, near), _point_id(w, far)) == (gid(7), None)
    assert _place(w, near) is not None
    assert _place(w, far) is not None


@pytest.mark.db
def test_the_distance_bound_is_exact_in_metres_not_degrees(w) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    # 0.0013 degrees of latitude is 144 m, 0.0008 is 89 m
    over, under = (
        _located(w, 1, LOUVRE[4] + 0.0013, LOUVRE[5]),
        _located(w, 2, LOUVRE[4] + 0.0008, LOUVRE[5]),
    )
    _batch(w, [over, under], 'store', POINT_VERSION)
    assert (_point_id(w, over), _point_id(w, under)) == (None, gid(7))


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
    read = 'SELECT point_gers_id, locality, geonames_id FROM photo_places WHERE photo_key = %s'
    first = w.sql(read, key)
    _batch(w, [key], 'store', POINT_VERSION)
    assert w.sql(read, key) == first
    assert first[0][0] == gid(7)


@pytest.mark.db
def test_a_new_data_set_version_replaces_the_points_and_a_policy_change_removes_them(w) -> None:
    key = _located(w, 1, 48.8610, 2.3380)
    _put_points(w, POINT_VERSION, LOUVRE)
    _batch(w, [key], 'store', POINT_VERSION)
    assert _point_id(w, key) == gid(7)
    _put_points(w, 'overture-2026-12-16.0', PYRAMIDE)
    _batch(w, [key], 'store', 'overture-2026-12-16.0')
    assert _point_id(w, key) == gid(3)
    _put_points(w, 'overture-2027-01-20.0', (9, gid(9), 'Far away', 'park', 10.0, 10.0))
    _batch(w, [key], 'store', 'overture-2027-01-20.0')
    assert _point_id(w, key) is None
    _batch(w, [key], 'store_coarse', 'overture-2027-01-20.0')
    assert _point_id(w, key) is None


@pytest.mark.db
def test_loading_a_data_set_replaces_the_points_and_reopens_the_places_of_every_library(
    w, tmp_path: Path
) -> None:
    # no set loaded yet: the module's earlier tests leave theirs behind
    w.sql('DELETE FROM geo_points')
    key = _located(w, 1, 48.8610, 2.3380)
    _batch(w, [key], 'store', None)
    assert _ledger(w, key) == 'done'
    _data_set(
        tmp_path,
        f'{gid(7)},Louvre Museum,art_museum,48.8606,2.3376,FR\n'
        f'{gid(3)},Pyramide,monument,48.8610,2.3381,FR\n',
    )
    done = asyncio.run(points_load.load(tmp_path))
    assert (done['version'], done['loaded']) == (POINT_VERSION, 2)
    assert w.sql('SELECT point_id, gers_id, name FROM geo_points ORDER BY point_id') == [
        (1, gid(7), 'Louvre Museum'),
        (2, gid(3), 'Pyramide'),
    ]
    assert _ledger(w, key) == 'pending'


@pytest.mark.db
def test_a_reinstall_with_a_reordered_file_keeps_every_photos_landmark(w, tmp_path: Path) -> None:
    """B1: the row ordinal changes with the file's order, the photo's landmark (its stable id) does not."""
    rows = (
        f'{gid(7)},Louvre Museum,art_museum,48.8606,2.3376,FR\n'
        f'{gid(3)},Pyramide du Louvre,monument,48.8610,2.3381,FR\n'
    )
    _data_set(tmp_path, rows)
    asyncio.run(points_load.load(tmp_path))
    key = _located(w, 1, 48.8610, 2.3380)
    _batch(w, [key], 'store', POINT_VERSION)
    named = w.run(lambda s: place_list.places(s, w.project, PlacesQuery(level='point')))
    again = tmp_path / 'again'
    again.mkdir()
    _data_set(again, ''.join(reversed(rows.splitlines(keepends=True))))
    asyncio.run(points_load.load(again))
    ordinals = dict(w.sql('SELECT gers_id, point_id FROM geo_points'))
    assert (ordinals[gid(3)], ordinals[gid(7)]) == (1, 2)  # renumbered
    assert named.places
    after = w.run(lambda s: place_list.places(s, w.project, PlacesQuery(level='point')))
    assert [(p.key, p.name) for p in after.places] == [(p.key, p.name) for p in named.places]
    assert after.places[0].name != poi.UNKNOWN_POINT


@pytest.mark.db
def test_two_rows_with_one_id_refuse_the_file_and_keep_the_loaded_set(w, tmp_path: Path) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    _data_set(
        tmp_path,
        f'{gid(3)},A,monument,48.8610,2.3381,FR\n{gid(3)},B,monument,48.8611,2.3381,FR\n',
    )
    with pytest.raises(poi.PointsDataError, match='one id'):
        asyncio.run(points_load.load(tmp_path))
    assert w.sql('SELECT gers_id FROM geo_points') == [(gid(7),)]


@pytest.mark.db
def test_a_file_with_a_wrong_row_count_leaves_the_loaded_set_in_place(w, tmp_path: Path) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    _data_set(tmp_path, f'{gid(3)},Pyramide,monument,48.8610,2.3381,FR\n')
    manifest_path = tmp_path / 'manifest.json'
    body = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest_path.write_text(json.dumps({**body, 'rows': 5}), encoding='utf-8')
    with pytest.raises(poi.PointsDataError, match='manifest says 5'):
        asyncio.run(points_load.load(tmp_path))
    assert w.sql('SELECT gers_id FROM geo_points') == [(gid(7),)]


@pytest.mark.db
def test_a_country_subset_loads_only_those_countries(w, tmp_path: Path) -> None:
    _data_set(
        tmp_path,
        f'{gid(7)},Louvre Museum,art_museum,48.8606,2.3376,FR\n'
        f'{gid(1)},Café Central,historic_site,48.2104,16.3655,AT\n',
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
        **{'gers_id': gid(7), 'name': 'Louvre Museum', 'kind': 'art_museum', 'metres': 55.0, **over}
    )


def _town() -> places_repo.NearestPlace:
    return places_repo.NearestPlace(1, 'Paris', 'FR', '11', 'Paris', 2.0)


def test_only_the_store_policy_keeps_the_landmark_and_a_drop_keeps_nothing() -> None:
    kept = places.place_row(7, 9, _town(), 'store', point=_near())
    assert kept is not None
    assert kept['point_gers_id'] == gid(7)
    coarse = places.place_row(7, 9, _town(), 'store_coarse', point=_near())
    assert coarse is not None
    assert coarse['point_gers_id'] is None
    assert places.place_row(7, 9, _town(), 'drop', point=_near()) is None


def test_a_landmark_far_from_every_town_still_names_a_photo_under_store() -> None:
    row = places.place_row(7, 9, None, 'store', country='AQ', point=_near(name='Station'))
    assert row is not None
    assert (row['country_code'], row['point_gers_id']) == ('AQ', gid(7))
    quiet = places.place_row(7, 9, None, 'store_coarse', country='AQ', point=_near())
    assert quiet is not None
    assert quiet['point_gers_id'] is None


# --- reads: the point key, the place filter, the place line, the places list ------------------------------


def test_the_point_key_is_a_filter_and_list_value_but_no_place_level_of_a_setting() -> None:
    assert point_key(gid(42)) == f'point:{gid(42)}'
    assert parse_point_key(f'point:{gid(42)}') == gid(42)
    assert parse_point_key('country:FR') is None
    for bad in (
        'point:', 'point:0', 'point:42', 'point:abc', 'point:1.5', f'point:{gid(42).hex}',
        f'point:{str(gid(42)).upper()}', f'point:{{{gid(42)}}}', f'point:{gid(42)} ',
    ):  # fmt: skip
        with pytest.raises(ValueError, match='point:<'):
            parse_point_key(bad)
    with pytest.raises(ValueError, match='is not country'):
        parse_place_key(f'point:{gid(42)}')


def test_the_place_filter_takes_a_point_and_binds_it() -> None:
    binder = Binder()
    scope = LibraryScope(
        project_id=uuid.uuid4(), location_policy='store', loaded_points={str(gid(42)): True}
    )
    sql = place_family.condition(
        'place', 'contains_any', [f'point:{gid(42)}', 'country:FR'], scope, binder
    )
    assert 'pp.point_gers_id = CAST(:' in sql
    assert gid(42) in binder.params.values()


def test_the_place_filter_refuses_a_landmark_the_loaded_set_lacks_and_one_nobody_resolved() -> None:
    key = f'point:{gid(42)}'
    gone = LibraryScope(
        project_id=uuid.uuid4(), location_policy='store', loaded_points={str(gid(42)): False}
    )
    with pytest.raises(ValueError, match='not in the places of interest now loaded'):
        place_family.condition('place', 'contains_any', [key], gone, Binder())
    unresolved = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
    with pytest.raises(ValueError, match='was not resolved for this request'):
        place_family.condition('place', 'contains_none', [key], unresolved, Binder())


def test_the_landmark_keys_of_a_filter_and_a_rule_are_what_the_request_resolves() -> None:
    from src.domain.library_filter import LibraryFilterSpec
    from src.services.library import query

    a, b = f'point:{gid(1)}', f'point:{gid(2)}'
    spec = LibraryFilterSpec(place=(b, 'country:FR', a, a))
    assert query.points_of(spec) == (str(gid(1)), str(gid(2)))
    rule = {
        'match': 'all',
        'rules': [{'field': 'place', 'op': 'contains_any', 'value': [b, 'country:FR']}],
    }
    assert query.points_in_rules([rule]) == [str(gid(2))]


def test_the_place_filter_refuses_a_malformed_point_and_a_dropped_policy_matches_nothing() -> None:
    scope = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
    with pytest.raises(ValueError, match='point:<'):
        place_family.condition('place', 'contains_any', ['point:x'], scope, Binder())
    dropped = LibraryScope(project_id=uuid.uuid4(), location_policy='drop')
    assert (
        place_family.condition('place', 'contains_any', [f'point:{gid(42)}'], dropped, Binder())
        == 'FALSE'
    )


def test_the_point_level_groups_by_the_point_and_leaves_the_name_to_the_page_lookup() -> None:
    sql = place_reads.places_sql('point', ['s.project_id = :project'], parent=None, after=False)
    assert "'point:' || pp.point_gers_id::text AS key" in sql
    assert 'pp.point_gers_id IS NOT NULL' in sql
    assert 'GROUP BY pp.point_gers_id' in sql


async def _place_line(monkeypatch: pytest.MonkeyPatch, row: dict[str, Any]) -> Any:
    async def place_row(_session: Any, _key: int) -> dict[str, Any]:
        return row

    monkeypatch.setattr(photo_detail.reads, 'place_row', place_row)
    return await photo_detail.place_of(None, 1)  # type: ignore[arg-type]  # the read is replaced


BASE_ROW: dict[str, Any] = {
    'country_code': 'FR', 'admin1': '11', 'locality': 'Paris', 'geonames_id': 2988507,
    'admin1_name': 'Ile-de-France', 'point_gers_id': None, 'point_name': None,
}  # fmt: skip


def test_a_photo_with_a_landmark_says_near_and_keeps_every_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    place = asyncio.run(
        _place_line(
            monkeypatch, {**BASE_ROW, 'point_gers_id': gid(7), 'point_name': 'Louvre Museum'}
        )
    )
    assert place.label == 'Near Louvre Museum, Paris, France'
    assert (place.point.key, place.point.name) == (f'point:{gid(7)}', 'Louvre Museum')
    assert place.locality.key == 'locality:2988507'


def test_a_photo_without_a_landmark_or_with_one_the_data_set_dropped_has_the_old_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = asyncio.run(_place_line(monkeypatch, BASE_ROW))
    assert (plain.label, plain.point) == ('Paris, France', None)
    gone = asyncio.run(
        _place_line(monkeypatch, {**BASE_ROW, 'point_gers_id': gid(7), 'point_name': None})
    )
    assert (gone.label, gone.point) == ('Paris, France', None)


def test_the_near_label_never_loses_the_town() -> None:
    assert poi.near_label('Eiffel Tower', 'Paris, France') == 'Near Eiffel Tower, Paris, France'
    assert poi.near_label('Eiffel Tower', '') == 'Near Eiffel Tower'


@pytest.mark.db
def test_the_places_list_lists_the_landmarks_with_their_names_and_the_filter_takes_the_key(
    w,
) -> None:
    _put_points(w, POINT_VERSION, LOUVRE, PYRAMIDE)
    # taken at the museum's own position (48.8610, 2.3380 lies 7 m from the pyramid and about 50 m from the
    # museum, so the nearest landmark of every photo was the pyramid); the first is then moved to it
    keys = [_located(w, n, LOUVRE[4], LOUVRE[5]) for n in (1, 2, 3)]
    _batch(w, keys, 'store', POINT_VERSION)
    assert {_point_id(w, k) for k in keys} == {gid(7)}
    w.sql('UPDATE photo_places SET point_gers_id = %s WHERE photo_key = %s', gid(3), keys[0])
    found = w.run(lambda s: place_list.places(s, w.project, PlacesQuery(level='point')))
    assert [(p.key, p.name, p.photo_count) for p in found.places] == [
        (f'point:{gid(7)}', 'Louvre Museum', 2),
        (f'point:{gid(3)}', 'Pyramide du Louvre', 1),
    ]
    inside = w.run(
        lambda s: place_list.places(s, w.project, PlacesQuery(level='point', parent='country:FR'))
    )
    assert {p.key for p in inside.places} == {f'point:{gid(3)}', f'point:{gid(7)}'}


@pytest.mark.db
def test_a_listed_landmark_the_data_set_no_longer_holds_gets_the_served_unknown_word(w) -> None:
    _put_points(w, POINT_VERSION, LOUVRE)
    key = _located(w, 1, 48.8610, 2.3380)
    _batch(w, [key], 'store', POINT_VERSION)
    _put_points(w, 'overture-2026-12-16.0')
    found = w.run(lambda s: place_list.places(s, w.project, PlacesQuery(level='point')))
    assert [p.name for p in found.places] == [poi.UNKNOWN_POINT]


# --- the install job, its served words and the route ---------------------------------------------------


class FakeJob:
    """The part of a ``JobContext`` the install job uses."""

    def __init__(self, params: dict[str, Any], *, cancel: bool = False) -> None:
        self.params = params
        self.seen: list[tuple[str, int, int | None]] = []
        self._cancel = cancel

    def cancelled(self) -> bool:
        return self._cancel

    async def progress(self, done: int, total: int | None = None, stage: str | None = None) -> None:
        self.seen.append((stage or '', done, total))


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    asked: list[list[str]] = []

    def fetch(argv: list[str], *, on_length: Any = None) -> int:
        asked.append(argv)
        if on_length is not None:
            on_length(10_000_000)
        time.sleep(0.05)
        out = Path(argv[argv.index('--out') + 1])
        out.mkdir()
        (out / 'points.csv.gz').write_bytes(b'x' * 10)
        return 0

    async def load(directory: Path, progress: Any) -> dict[str, Any]:
        await progress('verify', 0, None)
        await progress('load', 5, 5)
        return {'version': POINT_VERSION, 'loaded': 5, 'opened': 2}

    async def nothing_loaded() -> None:
        return None

    monkeypatch.setattr(points_job.points_fetch, 'main', fetch)
    monkeypatch.setattr(points_job.points_load, 'load', load)
    monkeypatch.setattr(points_job.points_load, 'loaded_version', nothing_loaded)
    return asked


def test_the_install_job_downloads_loads_and_serves_each_phase(fetched: list[list[str]]) -> None:
    job = FakeJob({'countries': ['AT', 'FR']})
    result = asyncio.run(points_job.run_points_job(job))  # type: ignore[arg-type]  # the used part of the context
    assert result == {'version': POINT_VERSION, 'loaded': 5, 'opened': 2}
    assert fetched[0][fetched[0].index('--countries') + 1] == 'AT,FR'
    phases = [phase for phase, _done, _total in job.seen]
    assert phases[0] == 'download'
    assert phases[-2:] == ['verify', 'load']
    assert set(phases) <= set(poi.PHASE_LABELS)


def test_the_download_progress_total_is_the_content_length_the_server_sent(
    fetched: list[list[str]],
) -> None:
    job = FakeJob({})
    asyncio.run(points_job.run_points_job(fake_job_context(job)))
    downloads = [(done, total) for phase, done, total in job.seen if phase == 'download']
    assert downloads
    assert all(total == 10_000_000 for _done, total in downloads)


def test_a_refused_download_fails_the_job_with_the_sentence_and_loads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[Path] = []

    def refused(argv: list[str], *, on_length: Any = None) -> int:
        raise FetchError(poi.NOT_PUBLISHED.format(release='2026-11-18.0'))

    async def load(directory: Path, progress: Any) -> dict[str, Any]:
        loaded.append(directory)
        return {}

    async def nothing_loaded() -> None:
        return None

    monkeypatch.setattr(points_job.points_fetch, 'main', refused)
    monkeypatch.setattr(points_job.points_load, 'load', load)
    monkeypatch.setattr(points_job.points_load, 'loaded_version', nothing_loaded)
    with pytest.raises(JobFailedError) as raised:
        asyncio.run(points_job.run_points_job(fake_job_context(FakeJob({}))))
    assert str(raised.value) == poi.NOT_PUBLISHED.format(release='2026-11-18.0')
    assert loaded == []


def test_a_cancelled_install_loads_nothing(fetched: list[list[str]]) -> None:
    job = FakeJob({}, cancel=True)
    assert asyncio.run(points_job.run_points_job(fake_job_context(job))) == {'cancelled': True}
    assert '--countries' not in fetched[0]


def test_the_countries_of_a_request_are_normalised_and_a_bad_code_is_refused() -> None:
    assert points_job._countries([' fr', 'AT', 'fr']) == ('AT', 'FR')
    assert points_job._countries(None) == ()
    with pytest.raises(ValueError, match='ISO'):
        points_job._countries(['FRA'])


def test_the_offer_says_its_sizes_in_decimal_words() -> None:
    offer = points_job._offer()
    assert (offer.download_label, offer.loaded_label) == ('375 MB', '730 MB')
    assert (
        offer.sentence
        == 'Downloads up to 375 MB and uses about 730 MB of database space once loaded.'
    )


def test_a_job_row_is_served_with_its_phase_and_state_in_words() -> None:
    row = points_repo.InstallJob(
        uuid.uuid4(), 'running', {}, {'stage': 'load', 'done': 20_000, 'total': 4_417_512}, None
    )
    served = points_job._install(row)
    assert (served.state_label, served.phase_label) == ('Running', 'Loading the places')
    assert (served.done, served.total) == (20_000, 4_417_512)
    failed = points_job._install(
        points_repo.InstallJob(uuid.uuid4(), 'failed', {}, {}, 'the license')
    )
    assert (failed.state_label, failed.phase, failed.done, failed.error) == (
        'Failed',
        None,
        0,
        'the license',
    )


def test_a_second_install_while_one_runs_is_refused_with_a_served_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[dict[str, Any]] = []

    async def busy(
        _session: Any, kind: str, project: Any, *, params: Any, requested_by: str
    ) -> None:
        started.append({'kind': kind, 'project': project, 'params': params})
        raise RequestRejectedError(409, {'error': 'job_busy', 'active_job_id': 'x'})

    async def nothing_loaded(_session: Any) -> None:
        return None

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _reason: str) -> Any:
        yield None

    monkeypatch.setattr(points_job, 'start_job', busy)
    monkeypatch.setattr(points_job, 'deployment_tx', tx)
    monkeypatch.setattr(points_job.repo, 'loaded_version', nothing_loaded)
    monkeypatch.setattr(points_job.repo, 'last_install', nothing_loaded)
    body = PointsInstallRequest(countries=['fr'])
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(points_job.start(fake_session(), body))
    assert raised.value.status_code == 409
    assert raised.value.detail == {
        'error': 'job_busy',
        'message': poi.INSTALL_BUSY,
        'active_job_id': 'x',
    }
    # no project: the table is shared by every library of the deployment
    assert started == [{'kind': 'library_points', 'project': None, 'params': {'countries': ['FR']}}]


def test_the_install_is_a_registered_job_kind_on_the_library_queue() -> None:
    from src.config.job_kinds import KINDS

    kind = KINDS['library_points']
    assert (kind.queue, kind.project_scope, kind.exclusive_group) == (
        'library',
        'deployment',
        'library_points',
    )


@pytest.mark.db
def test_the_status_says_not_downloaded_then_what_is_loaded(w) -> None:
    w.sql('DELETE FROM geo_points')
    before = w.run(lambda s: points_job.status(s))
    assert before.loaded is None
    assert before.sentence == poi.NOT_LOADED
    assert before.licence_sentence == poi.LICENCE_SENTENCE
    _put_points(w, POINT_VERSION + ':AT,FR', LOUVRE)
    after = w.run(lambda s: points_job.status(s))
    assert after.loaded is not None
    assert after.loaded.countries == ['AT', 'FR']
    assert 'for AT, FR' in after.sentence
    assert after.attribution_sentence.startswith(
        'Places of interest by the Overture Maps Foundation'
    )
