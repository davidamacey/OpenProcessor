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


def test_the_reference_altitude_is_the_signed_one_exiftool_composes_from_the_reference() -> None:
    # Composite:GPSAltitude is signed by GPSAltitudeRef; with no reference tag ExifTool composes
    # none (the raw 409 of such a file has no known side of sea level), and the product serves none.
    below = {'GPS:GPSAltitude': 3.0, 'GPS:GPSAltitudeRef': 1, 'Composite:GPSAltitude': -3.0}
    assert par.reference_fields(below)['altitude_m'] == -3.0
    assert par.reference_fields({'GPS:GPSAltitude': 409}) == {}
    assert par.reference_fields({'Composite:GPSAltitude': 21.5})['altitude_m'] == 21.5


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


# `exiftool -j -n -G3:4 -ee3 -a` of a GoPro clip: two one-second samples of two fixes each. A
# sample's GPSDateTime is the time of its first fix; a tag's last value in a sample has no copy number.
GPMF_JSON = json.dumps(
    [
        {
            'SourceFile': f'{ROOT}/v.mp4',
            'Doc1:SampleDuration': 1.0,
            'Doc1:GPSDateTime': '2024:05:01 08:20:30.000',
            'Doc1:Copy1:GPSLatitude': 1.0,
            'Doc1:GPSLatitude': 1.2,
            'Doc1:Copy1:GPSLongitude': 2.0,
            'Doc1:GPSLongitude': 2.2,
            'Doc2:Copy1:SampleDuration': 1.0,
            'Doc2:Copy1:GPSDateTime': '2024:05:01 08:20:31.000',
            'Doc2:Copy2:GPSLatitude': 1.4,
            'Doc2:Copy3:GPSLatitude': 1.6,
            'Doc2:Copy2:GPSLongitude': 2.4,
            'Doc2:Copy3:GPSLongitude': 2.6,
        }
    ]
)


def _fix_times(points: list[dict[str, Any]]) -> list[tuple[str, float]]:
    return [(p['t_utc'], p['lat']) for p in points]


def test_the_reference_track_keeps_every_recorded_fix_with_its_own_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    monkeypatch.setattr(par, 'run_exiftool', lambda args, **kw: GPMF_JSON)
    # ExifTool's gpx.fmt would give one point per sample: the sample's start time with the position
    # of its LAST fix (1.2, 1.6) and, first of all, an untimed point from the file's own atoms.
    assert _fix_times(par.stored_points(par.reference_fixes(Path(ROOT) / 'v.mp4'))) == [
        ('2024-05-01T08:20:30', 1.0),
        ('2024-05-01T08:20:31', 1.4),
        ('2024-05-01T08:20:31.500000', 1.6),
    ]


def test_a_sample_with_no_position_is_no_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    unlocked = json.dumps(
        [
            {
                'SourceFile': f'{ROOT}/v.mp4',
                'Doc1:SampleDuration': 1.0,
                'Doc1:GPSDateTime': '2024:05:01 08:20:30.000',
                'Doc1:GPSLatitude': 0,
                'Doc1:GPSLongitude': 0,
            }
        ]
    )
    monkeypatch.setattr(par, 'run_exiftool', lambda args, **kw: unlocked)
    assert par.reference_fixes(Path(ROOT) / 'v.mp4') == []


def _gpmf_samples(modes: list[int | None]) -> str:
    """`-G3:4 -ee3 -a` of one-fix samples one second apart; ExifTool numbers a tag's later values
    `Copy1`, `Copy2` ... across samples and the first one has no copy number."""
    row: dict[str, Any] = {'SourceFile': f'{ROOT}/v.mp4'}
    for i, mode in enumerate(modes):
        key = f'Doc{i + 1}:' + (f'Copy{i}:' if i else '')
        row[f'{key}GPSDateTime'] = f'2024:05:01 08:20:3{i}.000'
        row[f'{key}GPSLatitude'] = 1.0 + i
        row[f'{key}GPSLongitude'] = 2.0 + i
        if mode is not None:
            row[f'{key}GPSMeasureMode'] = mode
    return json.dumps([row])


def test_the_reference_track_drops_the_fixes_recorded_with_no_gps_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    calls: list[list[str]] = []

    def fake(args: list[str], **kw: Any) -> str:
        calls.append(args)
        return _gpmf_samples([None, 3, 0, None, 2])

    monkeypatch.setattr(par, 'run_exiftool', fake)
    # GPSF 0 = no lock, 2 or 3 = a 2D or 3D lock (gpmf-parser README); GPSF is sticky, so sample 4
    # follows sample 3's 0, and sample 1 (before any value) stays.
    got = par.reference_fixes(Path(ROOT) / 'v.mp4')
    assert [fix['lat'] for fix in got] == [1.0, 2.0, 5.0]
    assert '-GPSMeasureMode' in calls[0]

    monkeypatch.setattr(par, 'run_exiftool', lambda args, **kw: _gpmf_samples([0, 0, 0]))
    assert par.reference_fixes(Path(ROOT) / 'v.mp4') == []


def test_tracks_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.setattr(par, 'run_exiftool', lambda args, **kw: GPMF_JSON)
    served: dict[str, Any] = {
        'v.mp4': {
            'read': {'taken_utc': '2024-05-01T08:20:30Z'},
            'track': [
                {'t_utc': '2024-05-01T08:20:30.000000Z', 'lat': 1.0, 'lon': 2.0},
                {'t_utc': '2024-05-01T08:20:31.000000Z', 'lat': 1.4, 'lon': 2.4},
                {'t_utc': '2024-05-01T08:20:31.500000Z', 'lat': 1.6, 'lon': 2.6},
            ],
        }
    }
    res = par.score_tracks([Path(ROOT) / 'v.mp4'], Path(ROOT), served)
    assert res == {'videos_with_track': 1, 'failed': 0, 'failures': []}
    served['v.mp4']['track'].pop()
    served['v.mp4']['read'] = {'taken_utc': '2024-05-01T09:20:30Z'}
    res = par.score_tracks([Path(ROOT) / 'v.mp4'], Path(ROOT), served)
    assert res['failed'] == 1
    assert len(res['failures'][0]['problems']) == 3  # count, last fix, capture time


def test_a_served_point_that_is_no_recorded_fix_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.setattr(par, 'run_exiftool', lambda args, **kw: GPMF_JSON)
    track = [
        {'t_utc': '2024-05-01T08:20:30.000000Z', 'lat': 1.0, 'lon': 2.0},
        {'t_utc': '2024-05-01T08:20:31.000000Z', 'lat': 1.45, 'lon': 2.4},
        {'t_utc': '2024-05-01T08:20:31.500000Z', 'lat': 1.6, 'lon': 2.6},
    ]
    served = {'v.mp4': {'read': {'taken_utc': '2024-05-01T08:20:30Z'}, 'track': track}}
    res = par.score_tracks([Path(ROOT) / 'v.mp4'], Path(ROOT), served)
    assert res['failures'] == [{'file': 'v.mp4', 'problems': ['point 1 is no recorded fix']}]


def test_geotag_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / 'a.jpg').write_bytes(b'x')
    monkeypatch.setattr(par, 'reference_geotag', lambda *a: {'lat': 10.0, 'lon': 20.0})
    cases = [{'file': 'a.jpg', 'gpx': 'x.gpx'}]
    good = {'a.jpg': {'effective': {'location': {'latitude': 10.0000005, 'longitude': 20.0}}}}
    bad = {'a.jpg': {'effective': {'location': {'latitude': 10.00001, 'longitude': 20.0}}}}
    assert par.score_geotag(cases, tmp_path, good)['failed'] == 0
    assert par.score_geotag(cases, tmp_path, bad)['failed'] == 1


class _Source:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def apply_gpx_geotag(self, gpx_name: str, taken_from: str, taken_to: str) -> int:
        self.calls.append((gpx_name, taken_from, taken_to))
        return 2


def test_the_geotag_cases_are_applied_from_the_library_track_before_the_score() -> None:
    cases = [
        {'file': 'a.jpg', 'gpx': '/o/photos/track.gpx', 'time_utc': '2019-11-18T23:42:12Z'},
        {'file': 'b.jpg', 'gpx': '/o/photos/track.gpx', 'time_utc': '2019-11-18T23:42:09Z'},
    ]
    source = _Source()
    assert par.apply_cases(source, cases) == 2  # type: ignore[arg-type]
    assert source.calls == [('track.gpx', '2019-11-18T23:42:09', '2019-11-18T23:42:12')]
    with pytest.raises(par.ParityError, match='time_utc'):
        par.apply_cases(source, [{'file': 'a.jpg', 'gpx': 'x.gpx'}])  # type: ignore[arg-type]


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


def test_the_video_time_is_compared_with_the_first_fix() -> None:
    entry = {'read': {'taken_utc': '2020-01-01T10:00:00Z'}}
    ref = [{'t_utc': '2020-01-01T10:00:00.400000', 'lat': 1.0, 'lon': 2.0}]
    assert par.video_time_problem(entry, ref) is None
    late = [{'t_utc': '2020-01-01T10:00:01.500000', 'lat': 1.0, 'lon': 2.0}]
    assert par.video_time_problem(entry, late) == 'capture time 1.5 s from its first fix'
    assert par.video_time_problem({'read': {}}, ref) == 'no served UTC capture time'
