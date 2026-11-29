"""Points of interest (lane L-PL): the data set's manifest and rows, the fetch, the place line words.

Offline tests: no network, no database. The database tests (the nearest point, the policies, a re-run, a new
data set version, the install job) are the ``db`` tests at the end of this file, pending the wave run.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.datasets._common import FetchError
from scripts.library import fetch_points
from src.domain import points_of_interest as poi
from src.services.library import points_load


if TYPE_CHECKING:
    from pathlib import Path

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
    import asyncio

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
