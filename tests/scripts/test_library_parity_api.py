"""The served side of the metadata parity harness: the media ids come from the API, the wire names are
the product's, a served sub-second is compared at the reference's precision, and the script runs the
way the runbook runs it (`python -I`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import library_metadata_parity as par
from scripts.bench.library_parity_api import (
    ApiParityError,
    ApiSource,
    NotUnderRootError,
    SourceHosts,
    match_local,
    read_ingest_failures,
)


if TYPE_CHECKING:
    from collections.abc import Iterator


REPO = Path(__file__).resolve().parents[2]
LIB = '/curation/projects/lib/library'


class FakeApi:
    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        self.answers = answers
        self.asked: list[str] = []
        self.posted: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str) -> dict[str, Any]:
        self.asked.append(path)
        key = path.split('&cursor=', maxsplit=1)[0]
        return self.answers[key]

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        self.posted.append((path, body))
        return self.answers[path]


def _photo_api() -> FakeApi:
    meta = {'read': {'camera_model': 'X'}, 'effective': {'camera_model': 'X'}}
    return FakeApi(
        {
            f'{LIB}/timeline/buckets?granularity=month': {
                'buckets': [{'key': '2024-05', 'count': 1}, {'key': '2024-06', 'count': 0}],
                'undated_count': 1,
            },
            f'{LIB}/timeline/photos?bucket=2024-05&limit=500': {
                'photos': [{'image_id': 'a'}],
                'next_cursor': None,
            },
            f'{LIB}/timeline/photos?bucket=undated&limit=500': {
                'photos': [{'image_id': 'b'}],
                'next_cursor': None,
            },
            f'{LIB}/photos/a': {
                'folder': 'source/source_root/testset/d1',
                'file_name': 'x.jpg',
                'keywords': ['beach'],
            },
            f'{LIB}/photos/b': {
                'folder': 'source/source_root/other',
                'file_name': 'y.jpg',
                'keywords': [],
            },
            f'{LIB}/media/a/metadata': meta,
            f'{LIB}/media/b/metadata': meta,
        }
    )


HOSTS = SourceHosts(Path('/host/data'), {'archive': Path('/host/archive')})
ROOT = Path('/host/data/testset')


def test_photo_media_ids_are_found_through_the_timeline_and_matched_by_path() -> None:
    api = _photo_api()
    source = ApiSource(api, 'lib', [], HOSTS, Path('/host/data'))  # type: ignore[arg-type]
    served = source.photos()
    assert sorted(served) == ['other/y.jpg', 'testset/d1/x.jpg']
    assert served['other/y.jpg']['read'] == {'camera_model': 'X'}
    assert served['testset/d1/x.jpg']['effective']['keywords'] == ['beach']


def test_a_name_that_matches_two_files_or_none_stops_the_run() -> None:
    with pytest.raises(ApiParityError, match='matches 2'):
        match_local(['a/x.jpg', 'b/x.jpg'], '', 'x.jpg')
    with pytest.raises(ApiParityError, match='matches no file'):
        match_local(['a/x.jpg'], 'c', 'x.jpg')
    assert match_local(['a/x.jpg', 'b/x.jpg'], 'b', 'x.jpg') == 'b/x.jpg'


def test_a_video_is_read_from_the_tracks_list_its_detail_and_every_points_page() -> None:
    api = FakeApi(
        {
            f'{LIB}/tracks?limit=500': {
                'tracks': [
                    {'track_id': 't1', 'image_id': 'v1'},
                    {'track_id': 't2', 'image_id': None},
                ],
                'next_cursor': None,
            },
            f'{LIB}/videos/v1': {'file_name': 'clip.mp4', 'start_utc': '2019-11-18T23:42:08Z'},
            f'{LIB}/tracks/t1?limit=2000': {
                'points': [{'t_utc': 'a', 'lat': 1.0, 'lon': 2.0}],
                'next_points_cursor': 'c2',
            },
            f'{LIB}/tracks/t1?limit=2000&points_cursor=c2': {
                'points': [{'t_utc': 'b', 'lat': 1.5, 'lon': 2.5}],
                'next_points_cursor': None,
            },
        }
    )
    served = ApiSource(api, 'lib', ['sub/clip.mp4'], HOSTS, ROOT).videos()  # type: ignore[arg-type]
    assert served['sub/clip.mp4']['read'] == {'taken_utc': '2019-11-18T23:42:08Z'}
    assert [p['t_utc'] for p in served['sub/clip.mp4']['track']] == ['a', 'b']


def test_the_failures_of_an_ingest_run_are_read_page_by_page_until_the_last_cursor() -> None:
    url = '/curation/projects/lib/ingest/bulk/r1/failures'
    first = {'path': '/data/source/a.dng', 'error_kind': 'no_embedded_jpeg'}
    second = {'path': '/data/source/b.raw', 'error_kind': 'not_a_raw'}
    third = {'path': '/data/source/c.dng', 'error_kind': 'decode_failed'}
    pages: Iterator[dict[str, Any]] = iter(
        [
            {'total': 3, 'items': [first, second], 'next_cursor': 'c2'},
            {'total': 3, 'items': [third], 'next_cursor': None},
        ]
    )
    api = FakeApi({})

    def get(path: str) -> dict[str, Any]:
        api.asked.append(path)
        return next(pages)

    api.get = get  # type: ignore[method-assign]
    assert read_ingest_failures(api, 'lib', 'r1') == [first, second, third]  # type: ignore[arg-type]
    assert api.asked == [f'{url}?limit=500', f'{url}?limit=500&cursor=c2']


def test_the_served_wire_names_and_a_sub_second_compare_at_the_references_precision() -> None:
    entry = {
        'read': {
            'taken_local': '2024-05-01T10:20:30.45',
            'taken_utc': '2024-05-01T08:20:30.45Z',
            'location': {'latitude': 1.5, 'longitude': 2.5},
        }
    }
    got = par.served_fields(entry)
    assert (got['lat'], got['lon']) == (1.5, 2.5)
    assert got['taken_local'] == '2024-05-01T10:20:30'
    assert got['taken_utc'] == '2024-05-01T08:20:30'


def test_the_served_altitude_is_read_from_the_location_block() -> None:
    # CaptureLocationWire carries altitude_m inside `location`, beside latitude and longitude.
    entry = {'read': {'location': {'latitude': 1.5, 'longitude': 2.5, 'altitude_m': 409.0}}}
    assert par.served_fields(entry)['altitude_m'] == 409.0
    assert 'altitude_m' not in par.served_fields(
        {'read': {'location': {'latitude': 1.5, 'longitude': 2.5}}}
    )


def _gpx_api(geotag: dict[str, Any]) -> FakeApi:
    return FakeApi(
        {
            f'{LIB}/tracks?limit=500': {
                'tracks': [
                    {'track_id': 't0', 'image_id': 'v1', 'file_name': 'track.gpx'},
                    {'track_id': 't1', 'image_id': None, 'file_name': 'track.gpx'},
                    {'track_id': 't2', 'image_id': None, 'file_name': 'other.gpx'},
                ],
                'next_cursor': None,
            },
            f'{LIB}/tracks/t1/geotag': geotag,
        }
    )


def test_a_gpx_beside_the_photos_is_applied_to_the_unplaced_photos_of_its_time_window() -> None:
    api = _gpx_api({'n_media': 3, 'job_id': None, 'op_id': 'op1', 'dry_run': False, 'samples': []})
    source = ApiSource(api, 'lib', [], HOSTS, ROOT)  # type: ignore[arg-type]
    placed = source.apply_gpx_geotag('track.gpx', '2019-11-18T23:42:09', '2019-11-18T23:42:20')
    assert placed == 3
    assert api.posted == [
        (
            f'{LIB}/tracks/t1/geotag',
            {
                'selection': {
                    'filter': {
                        'has_location': False,
                        'taken_from': '2019-11-18T23:42:09',
                        'taken_to': '2019-11-18T23:42:20',
                    }
                },
                'camera_offset_minutes': 0,
                'dry_run': False,
            },
        )
    ]


def test_a_gpx_the_library_does_not_hold_stops_the_run_with_its_name() -> None:
    api = _gpx_api({})
    source = ApiSource(api, 'lib', [], HOSTS, ROOT)  # type: ignore[arg-type]
    with pytest.raises(ApiParityError, match=r"no track from a file named 'gone.gpx'"):
        source.apply_gpx_geotag('gone.gpx', '2019-11-18T23:42:09', '2019-11-18T23:42:20')
    assert api.posted == []


def test_a_geotag_that_is_queued_as_a_job_stops_the_run() -> None:
    api = _gpx_api({'n_media': 900, 'job_id': 'j1', 'op_id': None, 'dry_run': False, 'samples': []})
    source = ApiSource(api, 'lib', [], HOSTS, ROOT)  # type: ignore[arg-type]
    with pytest.raises(ApiParityError, match='job j1'):
        source.apply_gpx_geotag('track.gpx', '2019-11-18T23:42:09', '2019-11-18T23:42:20')


def test_the_script_runs_with_isolated_python_from_any_directory(tmp_path: Path) -> None:
    done = subprocess.run(  # nosec B603  fixed argv
        [sys.executable, '-I', str(REPO / 'scripts/bench/library_metadata_parity.py'), '--help'],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert '--media-ids' not in done.stdout


def test_a_served_photo_outside_root_is_left_out_and_counted() -> None:
    api = _photo_api()  # serves testset/d1/x.jpg and other/y.jpg; only the first is under --root
    source = ApiSource(api, 'lib', [], HOSTS, ROOT)  # type: ignore[arg-type]
    served = source.photos()
    assert sorted(served) == ['d1/x.jpg']
    assert source.left_out == 1
    assert [p for p in api.asked if p.endswith('/media/b/metadata')] == []


def test_a_key_of_a_named_alias_maps_through_the_alias_folder() -> None:
    hosts = SourceHosts(Path('/host/data'), {'archive': Path('/host/archive')})
    assert hosts.relative('source/archive/2019/a.jpg', Path('/host/archive')) == '2019/a.jpg'


def test_an_alias_with_no_host_folder_stops_the_run_with_its_name() -> None:
    with pytest.raises(ApiParityError, match=r"alias 'nightly'.*--source-alias"):
        HOSTS.relative('source/nightly/a.jpg', ROOT)


def test_a_key_outside_the_source_roots_is_left_out_not_matched() -> None:
    with pytest.raises(NotUnderRootError):
        HOSTS.relative('store/projects/1/originals/ab/' + 'c' * 64, ROOT)
    with pytest.raises(NotUnderRootError):
        HOSTS.relative('client-id-17/x.jpg', ROOT)


def test_alias_arguments_parse_as_name_equals_folder() -> None:
    assert SourceHosts.parse_aliases(['archive=/a', 'n=/b']) == {
        'archive': Path('/a'),
        'n': Path('/b'),
    }
    with pytest.raises(ApiParityError, match='NAME=DIR'):
        SourceHosts.parse_aliases(['archive'])
