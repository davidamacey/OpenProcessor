"""Offline tests of the metadata parity harness, the test-set fetcher helpers and the manifest tool.

The reference reader is replaced by canned ExifTool answers; no network and no exiftool run.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import library_metadata_parity as par, library_source_manifest as man
from scripts.datasets import fetch_metadata_testset as fetch
from scripts.datasets._common import FetchError


if TYPE_CHECKING:
    from pathlib import Path

ROOT = '/data/set'


def _ref_row(i: int, lat: float = 48.123456789, model: str | None = None) -> dict[str, object]:
    return {
        'SourceFile': f'{ROOT}/p{i}.jpg',
        'IFD0:Make': 'Canon',
        'IFD0:Model': model or f'M{i}',
        'ExifIFD:DateTimeOriginal': '2024:05:01 10:20:30',
        'ExifIFD:OffsetTimeOriginal': '+02:00',
        'GPS:GPSLatitude': lat,
        'GPS:GPSLatitudeRef': 'S',
        'GPS:GPSLongitude': 11.5,
        'GPS:GPSLongitudeRef': 'E',
    }


def _served(i: int, lat: float = -48.123456789) -> dict[str, object]:
    return {
        'read': {
            'camera_make': 'Canon',
            'camera_model': f'M{i}',
            'taken_local': '2024-05-01T10:20:30',
            'offset_minutes': 120,
            'taken_utc': '2024-05-01T08:20:30',
            'location': {'latitude': lat, 'longitude': 11.5},
        }
    }


def test_reference_fields_signs_and_utc() -> None:
    ref = par.reference_fields(_ref_row(1))
    assert ref['lat'] == pytest.approx(-48.123456789)
    assert ref['offset_minutes'] == 120
    assert ref['taken_utc'] == '2024-05-01T08:20:30'


def test_fields_mode_parity_and_mismatch() -> None:
    from pathlib import Path

    reference = {f'{ROOT}/p{i}.jpg': _ref_row(i) for i in range(5)}
    served = {f'p{i}.jpg': _served(i) for i in range(5)}
    ok = par.compare_fields(reference, served, Path(ROOT))
    assert ok['parity'] == 1.0
    assert ok['models'] == 5
    served['p2.jpg'] = _served(2, lat=-48.1234578)  # 1e-6 off, beyond 1e-7
    del served['p3.jpg']
    bad = par.compare_fields(reference, served, Path(ROOT))
    assert bad['parity'] < 1.0
    assert {m['file'] for m in bad['mismatches']} == {'p2.jpg', 'p3.jpg'}


def test_files_the_library_does_not_serve_are_counted_apart_and_still_fail_the_bar() -> None:
    from pathlib import Path

    reference = {f'{ROOT}/p{i}.jpg': _ref_row(i) for i in range(2)}
    reference[f'{ROOT}/raw/r1.CR2'] = {**_ref_row(7), 'SourceFile': f'{ROOT}/raw/r1.CR2'}
    served = {f'p{i}.jpg': _served(i) for i in range(2)}
    res = par.compare_fields(reference, served, Path(ROOT))
    assert res['not_served_files'] == {'.cr2': 1}
    assert res['parity_of_served_files'] == 1.0
    assert res['parity'] < 1.0  # the bar counts every file the reference reads


GPX = """<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/0"><trk><trkseg>
<trkpt lat="1.0" lon="2.0"><ele>3</ele><time>2024-05-01T08:20:30Z</time></trkpt>
<trkpt lat="1.5" lon="2.5"><ele>3</ele><time>2024-05-01T08:20:31Z</time></trkpt>
</trkseg></trk></gpx>"""


def test_tracks_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.setattr(par, 'run_exiftool', lambda args, **kw: GPX)
    served: dict[str, Any] = {
        'v.mp4': {
            'read': {'taken_utc': '2024-05-01T08:20:30'},
            'track': [
                {'t_utc': '2024-05-01T08:20:30', 'lat': 1.0, 'lon': 2.0},
                {'t_utc': '2024-05-01T08:20:31', 'lat': 1.5, 'lon': 2.5},
            ],
        }
    }
    res = par.score_tracks([Path(ROOT) / 'v.mp4'], Path(ROOT), served, Path('gpx.fmt'))
    assert res == {'videos_with_track': 1, 'failed': 0, 'failures': []}
    served['v.mp4']['track'].pop()
    served['v.mp4']['read'] = {'taken_utc': '2024-05-01T09:20:30'}
    res = par.score_tracks([Path(ROOT) / 'v.mp4'], Path(ROOT), served, Path('gpx.fmt'))
    assert res['failed'] == 1
    assert len(res['failures'][0]['problems']) == 2  # count and capture time


def test_geotag_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / 'a.jpg').write_bytes(b'x')
    monkeypatch.setattr(par, 'reference_geotag', lambda *a: {'lat': 10.0, 'lon': 20.0})
    cases = [{'file': 'a.jpg', 'gpx': 'x.gpx'}]
    good = {'a.jpg': {'effective': {'location': {'latitude': 10.0000005, 'longitude': 20.0}}}}
    bad = {'a.jpg': {'effective': {'location': {'latitude': 10.00001, 'longitude': 20.0}}}}
    assert par.score_geotag(cases, tmp_path, good)['failed'] == 0
    assert par.score_geotag(cases, tmp_path, bad)['failed'] == 1


def test_roundtrip_mode() -> None:
    eff = {
        'taken_local': 'T',
        'offset_minutes': 60,
        'location': {'latitude': 1, 'longitude': 2},
        'title': 't',
        'keywords': ['b', 'a'],
    }
    before = {'a.jpg': {'effective': eff}}
    same = {'a.jpg': {'effective': {**eff, 'keywords': ['a', 'b']}}}
    assert par.score_roundtrip(before, same)['failed'] == 0
    lost = {'a.jpg': {'effective': {**eff, 'title': None}}}
    assert par.score_roundtrip(before, lost)['failures'] == [{'file': 'a.jpg', 'fields': ['title']}]


def test_short_sample_is_not_scored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'p0.jpg').write_bytes(b'x')
    monkeypatch.setattr(par, 'reference_json', lambda paths: {str(paths[0]): _ref_row(0)})
    served = tmp_path / 'served.json'
    served.write_text(json.dumps({'p0.jpg': _served(0)}))
    monkeypatch.setattr(
        par, 'reference_json', lambda paths: {f'{tmp_path.resolve()}/p0.jpg': _ref_row(0)}
    )
    code = par.main(['fields', '--root', str(tmp_path), '--served', str(served)])
    out = capsys.readouterr().out
    assert code == 2
    assert out.index('fields: parity') < out.index('INSUFFICIENT SAMPLE')
    assert 'PASS' not in out


def test_manifest_snapshot_and_compare(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    (src / 'd').mkdir(parents=True)
    (src / 'a.jpg').write_bytes(b'one')
    (src / 'd' / 'b.jpg').write_bytes(b'two')
    before, after = tmp_path / 'b.json', tmp_path / 'a.json'
    assert man.main(['snapshot', str(src), str(before)]) == 0
    man.main(['snapshot', str(src), str(after)])
    assert man.main(['compare', str(before), str(after)]) == 0
    (src / 'a.jpg').write_bytes(b'ONE')
    (src / 'c.jpg').write_bytes(b'new')
    (src / 'd' / 'b.jpg').unlink()
    man.main(['snapshot', str(src), str(after)])
    assert man.main(['compare', str(before), str(after)]) == 1
    assert man.diff(json.loads(before.read_text()), json.loads(after.read_text())) == [
        'removed d/b.jpg',
        'added c.jpg',
        'changed a.jpg',
    ]


def test_fetch_helpers_and_licence_refusal(tmp_path: Path) -> None:
    extra = tmp_path / 'extra.json'
    extra.write_text(
        json.dumps([{'url': 'https://e.org/v.mp4', 'name': 'v', 'licence': '', 'licence_url': ''}])
    )
    with pytest.raises(FetchError):
        fetch.candidates_extra(extra)
    rows = [{'path': 'a/x.jpg', 'sha256': '1'}]
    fetch.merge_manifest(tmp_path, rows)
    merged = fetch.merge_manifest(tmp_path, [{'path': 'b/y.jpg', 'sha256': '2'}])
    assert [r['path'] for r in merged['files']] == ['a/x.jpg', 'b/y.jpg']


def test_the_video_time_is_compared_with_the_first_fix_that_has_a_time() -> None:
    # A GoPro track often starts with points written before the GPS clock was set.
    entry = {'read': {'taken_utc': '2020-01-01T10:00:00'}}
    ref = [
        {'t_utc': '', 'lat': 1.0, 'lon': 2.0},
        {'t_utc': '2020-01-01T10:00:00.400', 'lat': 1.0, 'lon': 2.0},
    ]
    assert par.video_time_problem(entry, ref) is None


def test_a_reference_track_with_no_time_is_named_not_crashed() -> None:
    entry = {'read': {'taken_utc': '2020-01-01T10:00:00'}}
    ref = [{'t_utc': '', 'lat': 1.0, 'lon': 2.0}]
    assert par.video_time_problem(entry, ref) == 'the reference track has no timed fix'
