"""Offline tests of the metadata parity harness, the test-set fetcher helpers and the manifest tool.

The reference reader is replaced by canned ExifTool answers; no network and no exiftool run.
"""

from __future__ import annotations

import argparse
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
        'Composite:GPSLatitude': -lat,  # what ExifTool composes from the value and its reference
        'Composite:GPSLongitude': 11.5,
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
    fix = {'Composite:GPSLatitude': 47.5, 'Composite:GPSLongitude': 8.25}
    below = {**fix, 'GPS:GPSAltitude': 3.0, 'GPS:GPSAltitudeRef': 1, 'Composite:GPSAltitude': -3.0}
    assert par.reference_fields(below)['altitude_m'] == -3.0
    assert 'altitude_m' not in par.reference_fields({**fix, 'GPS:GPSAltitude': 409})
    assert par.reference_fields({**fix, 'Composite:GPSAltitude': 21.5})['altitude_m'] == 21.5


@pytest.mark.parametrize(
    'tags',
    [
        # raw.pixls.us DJI and Leica DNG: a position of exactly 0,0
        {'Composite:GPSLatitude': 0, 'Composite:GPSLongitude': 0},
        # Panasonic DMC-TZ61 RW2: a latitude of 17056881.85
        {'Composite:GPSLatitude': 17056881.853375, 'Composite:GPSLongitude': 17056881.85},
        {'Composite:GPSLatitude': 47.5, 'Composite:GPSLongitude': 181.0},
        # Hasselblad L2D-20c DNG: a real position flagged void, which the product reads as none
        {'GPS:GPSStatus': 'V', 'Composite:GPSLatitude': -33.8, 'Composite:GPSLongitude': 151.3},
    ],
)
def test_a_position_the_product_reads_as_none_is_absent_in_the_reference_too(
    tags: dict[str, object],
) -> None:
    row = {**tags, 'GPS:GPSLatitude': 1.0, 'GPS:GPSLongitude': 1.0, 'Composite:GPSAltitude': 5.0}
    assert not {'lat', 'lon', 'altitude_m'} & par.reference_fields(row).keys()


def test_a_time_the_product_reads_as_none_is_absent_in_the_reference_too() -> None:
    # raw.pixls.us Olympus ORF: a camera whose clock was never set writes zeros
    unset = {
        'ExifIFD:DateTimeOriginal': '0000:00:00 00:00:00',
        'ExifIFD:OffsetTimeOriginal': '+01:00',
    }
    assert par.reference_fields(unset) == {}
    assert par.reference_fields({'ExifIFD:DateTimeOriginal': '2017:5:16 16:44:18'}) == {}
    assert par.reference_fields({'ExifIFD:DateTimeOriginal': '2017:05:16 16:44:18'}) == {
        'taken_local': '2017-05-16T16:44:18'
    }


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


def _raw_row(name: str, i: int, *, preview: bool, kind: str = 'CR2') -> dict[str, object]:
    row: dict[str, object] = {
        **_ref_row(i),
        'SourceFile': f'{ROOT}/{name}',
        'File:FileType': kind,
    }
    if preview:
        row['IFD0:PreviewImage'] = '(Binary data 5900891 bytes, use -b option to extract)'
        row['IFD1:ThumbnailImage'] = '(Binary data 14944 bytes, use -b option to extract)'
    return row


def test_a_lone_raw_is_compared_with_the_photo_the_product_serves_for_it() -> None:
    from pathlib import Path

    reference = {
        f'{ROOT}/p0.jpg': _ref_row(0),
        f'{ROOT}/raw/r1.CR2': _raw_row('raw/r1.CR2', 1, preview=True),
    }
    served = {'p0.jpg': _served(0), 'raw/r1.CR2': _served(1)}
    res = par.compare_fields(reference, served, Path(ROOT))
    assert res['parity'] == 1.0
    assert res['not_served_files'] == {}
    assert res['not_served_by_design'] == {}
    served['raw/r1.CR2'] = _served(1, lat=-48.0)  # a wrong value of the lone RAW's photo fails
    assert par.compare_fields(reference, served, Path(ROOT))['parity'] < 1.0


def test_a_raw_with_no_picture_inside_is_not_served_by_design_and_is_not_scored() -> None:
    from pathlib import Path

    reference = {
        f'{ROOT}/p0.jpg': _ref_row(0),
        f'{ROOT}/raw/g1.GPR': _raw_row('raw/g1.GPR', 1, preview=False, kind='GPR'),
        f'{ROOT}/raw/b2.TIF': _raw_row('raw/b2.TIF', 2, preview=False, kind='IIQ'),
        f'{ROOT}/scan.tif': {
            **_ref_row(3),
            'SourceFile': f'{ROOT}/scan.tif',
            'File:FileType': 'TIFF',
        },
    }
    served = {'p0.jpg': _served(0), 'scan.tif': _served(3)}
    res = par.compare_fields(reference, served, Path(ROOT))
    assert res['not_served_by_design'] == {'.gpr': 1, '.tif': 1}
    assert res['not_served_files'] == {}
    assert res['parity'] == 1.0
    assert (res['files'], res['reference_files']) == (2, 4)
    # nothing names them in an ingest run: predicted by the reference's tags, not verified
    assert res['verified_no_embedded_jpeg'] == 0
    assert res['unverified_no_picture'] == ['raw/b2.TIF', 'raw/g1.GPR']


def _orphans() -> dict[str, dict[str, object]]:
    return {
        f'{ROOT}/p0.jpg': _ref_row(0),
        f'{ROOT}/raw/g1.GPR': _raw_row('raw/g1.GPR', 1, preview=False, kind='GPR'),
        # ExifTool lists a PreviewImage of a CR3, but the bytes are no JPEG: the ingest said so
        f'{ROOT}/raw/c1.CR3': _raw_row('raw/c1.CR3', 2, preview=True, kind='CR3'),
    }


def test_a_raw_the_ingest_run_names_no_embedded_jpeg_counts_toward_n_and_never_toward_parity() -> (
    None
):
    from pathlib import Path

    refused = frozenset({f'{ROOT}/raw/g1.GPR', f'{ROOT}/raw/c1.CR3'})
    res = par.compare_fields(_orphans(), {'p0.jpg': _served(0)}, Path(ROOT), refused)
    assert (res['files'], res['reference_files']) == (3, 3)
    assert res['verified_no_embedded_jpeg'] == 2
    assert res['models'] == 3
    assert res['not_served_by_design'] == {'.gpr': 1, '.cr3': 1}
    assert (res['fields_checked'], res['parity']) == (7, 1.0)  # only p0.jpg is scored: seven fields
    assert res['unverified_no_picture'] == []


def test_a_raw_with_no_picture_that_the_ingest_run_does_not_name_is_not_in_the_sample() -> None:
    from pathlib import Path

    refused = frozenset({f'{ROOT}/raw/c1.CR3'})  # g1.GPR is predicted but not named
    res = par.compare_fields(_orphans(), {'p0.jpg': _served(0)}, Path(ROOT), refused)
    assert (res['files'], res['verified_no_embedded_jpeg']) == (2, 1)
    assert res['unverified_no_picture'] == ['raw/g1.GPR']


def test_a_raw_the_run_refused_but_the_library_serves_is_scored_as_a_photo() -> None:
    from pathlib import Path

    refused = frozenset({f'{ROOT}/raw/c1.CR3'})
    served = {'p0.jpg': _served(0), 'raw/c1.CR3': _served(9)}
    res = par.compare_fields(_orphans(), served, Path(ROOT), refused)
    assert res['verified_no_embedded_jpeg'] == 0
    assert res['parity'] < 1.0  # served, so it is compared and the values differ


def test_the_refused_files_are_those_the_failures_name_with_that_kind_by_host_path() -> None:
    par.use_exiftool(par.ExifToolRunner(('exiftool',), (('/srv/set', '/data/source'),)))
    try:
        failures = [
            {'path': '/data/source/raw/a.dng\x1f77:4', 'error_kind': 'no_embedded_jpeg'},
            {'path': '/data/source/raw/b.raw\x1f78:4', 'error_kind': 'not_a_raw'},
            {'path': '/data/source/raw/c.dng', 'error_kind': 'decode_failed'},
        ]
        assert par.refused_no_picture(failures) == {'/srv/set/raw/a.dng'}
    finally:
        par.use_exiftool(par.ExifToolRunner())


def _args(**given: object) -> argparse.Namespace:
    base = {'ingest_run': None, 'run_id': None, 'api_base': None, 'project': None}
    return argparse.Namespace(**{**base, **given})


def test_the_failures_come_from_a_saved_run_and_a_truncated_one_is_refused(tmp_path: Path) -> None:
    saved = tmp_path / 'run.json'
    saved.write_text(json.dumps({'failures': [{'path': 'x'}], 'failures_total': 1}))
    assert par.ingest_failures(_args(ingest_run=saved)) == [{'path': 'x'}]
    saved.write_text(json.dumps({'failures': [{'path': 'x'}], 'failures_total': 351}))
    with pytest.raises(par.ParityError, match='1 of 351'):
        par.ingest_failures(_args(ingest_run=saved))
    saved.write_text('[]')
    with pytest.raises(par.ParityError, match='no "failures" list'):
        par.ingest_failures(_args(ingest_run=saved))


def test_the_failures_flags_are_one_source_and_the_route_needs_a_stack() -> None:
    assert par.ingest_failures(_args()) == []
    with pytest.raises(par.ParityError, match='not both'):
        par.ingest_failures(_args(ingest_run='a.json', run_id='r'))
    with pytest.raises(par.ParityError, match='--api-base and --project'):
        par.ingest_failures(_args(run_id='r'))


def test_a_raw_with_a_picture_the_product_did_not_serve_still_fails_the_bar() -> None:
    from pathlib import Path

    reference = {f'{ROOT}/raw/r1.CR2': _raw_row('raw/r1.CR2', 1, preview=True)}
    res = par.compare_fields(reference, {}, Path(ROOT))
    assert res['not_served_files'] == {'.cr2': 1}
    assert res['not_served_by_design'] == {}
    assert res['parity'] == 0.0


def _leaf_row() -> dict[str, object]:
    # a Leaf MOS lists a 24 KB PreviewImage (ExifTool reads it) whose JPEG no decoder opens
    return {
        **_raw_row('raw/l1.MOS', 1, preview=False, kind='MOS'),
        'Leaf:PreviewImage': '(Binary data 24132 bytes, use -b option to extract)',
    }


def test_a_raw_the_product_refused_as_undecodable_counts_only_when_a_second_decoder_agrees() -> (
    None
):
    from pathlib import Path

    reference = {f'{ROOT}/p0.jpg': _ref_row(0), f'{ROOT}/raw/l1.MOS': _leaf_row()}
    served = {'p0.jpg': _served(0)}
    named = frozenset({f'{ROOT}/raw/l1.MOS'})

    verified = par.compare_fields(reference, served, Path(ROOT), undecodable=named)
    assert (verified['files'], verified['verified_undecodable']) == (2, 1)
    assert verified['not_served_by_design'] == {'.mos': 1}
    assert (verified['not_served_files'], verified['parity']) == ({}, 1.0)
    assert verified['verified_no_embedded_jpeg'] == 0

    # the product's word alone is not enough: with no verified refusal the RAW has a picture
    # ExifTool lists, so the file is one the product lost
    lost = par.compare_fields(reference, served, Path(ROOT))
    assert lost['not_served_files'] == {'.mos': 1}
    assert lost['parity'] < 1.0


def test_the_undecodable_failures_are_checked_with_the_second_decoder_by_host_path() -> None:

    par.use_exiftool(par.ExifToolRunner(('exiftool',), (('/srv/set', '/data/source'),)))
    try:
        failures = [
            {'path': '/data/source/raw/l1.MOS\x1f77:4', 'error_kind': 'undecodable_picture'},
            {'path': '/data/source/raw/l2.MOS\x1f78:4', 'error_kind': 'undecodable_picture'},
            {'path': '/data/source/raw/a.dng', 'error_kind': 'no_embedded_jpeg'},
            {'path': '/data/source/raw/c.dng', 'error_kind': 'decode_failed'},
        ]
        reference = {'/srv/set/raw/l1.MOS': _leaf_row(), '/srv/set/raw/l2.MOS': _leaf_row()}
        read: list[tuple[str, str]] = []

        def read_tag(path: Path, tag: str) -> bytes:
            read.append((str(path), tag))
            return b'\xff\xd8\xff damaged' if path.name == 'l1.MOS' else _jpeg_bytes()

        got = par.refused_undecodable(failures, reference, read_tag)
    finally:
        par.use_exiftool(par.ExifToolRunner())
    assert got == {'/srv/set/raw/l1.MOS'}, 'l2.MOS has a picture a second decoder reads'
    assert ('/srv/set/raw/l1.MOS', 'Leaf:PreviewImage') in read


def _jpeg_bytes() -> bytes:
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new('RGB', (16, 16), (10, 20, 30)).save(out, 'JPEG')
    return out.getvalue()


def test_a_tag_is_read_with_the_configured_exiftool_as_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    from pathlib import Path

    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[bytes]:
        seen.append(argv)
        assert kw.get('text') is not True, 'a picture is bytes, never decoded as text'
        return subprocess.CompletedProcess(argv, 0, stdout=b'\xff\xd8\xff', stderr=b'')

    monkeypatch.setattr(par.subprocess, 'run', fake_run)
    monkeypatch.setattr(par, '_runner', _in_stack())
    assert (
        par.read_tag_bytes(Path(f'{HOST_DATA}/raw/l1.MOS'), 'Leaf:PreviewImage') == b'\xff\xd8\xff'
    )
    assert seen == [
        [
            *['docker', 'exec', '-i', 'op-c4-api-1', 'exiftool'],
            *['-b', '-Leaf:PreviewImage', f'{STACK_DATA}/raw/l1.MOS'],
        ]
    ]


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


HOST_DATA = '/srv/media'
STACK_DATA = '/data/source'


def _in_stack() -> par.ExifToolRunner:
    return par.ExifToolRunner.parse(
        'docker exec -i op-c4-api-1 exiftool', [f'{HOST_DATA}={STACK_DATA}']
    )


def test_the_default_reference_is_the_exiftool_of_the_host() -> None:
    assert par.ExifToolRunner.parse(None, []).command(['-ver']) == ['exiftool', '-ver']
    assert par.ExifToolRunner().command(['-ver']) == ['exiftool', '-ver']


def test_the_reference_command_is_the_prefix_and_the_host_paths_become_the_stacks() -> None:
    video = f'{HOST_DATA}/video_testset/gpmf/hero6.mp4'
    got = _in_stack().command(
        ['-j', '-n', video, f'-geotag={HOST_DATA}/x.gpx', HOST_DATA, '/tmp/gpx.fmt']
    )
    assert got == [
        *('docker', 'exec', '-i', 'op-c4-api-1', 'exiftool'),
        *('-j', '-n', f'{STACK_DATA}/video_testset/gpmf/hero6.mp4'),
        f'-geotag={STACK_DATA}/x.gpx',
        STACK_DATA,
        '/tmp/gpx.fmt',  # outside the map: left as it is
    ]


def test_a_path_that_only_starts_with_the_host_folders_name_is_not_mapped() -> None:
    other = f'{HOST_DATA}-other/a.mp4'
    assert _in_stack().command([other])[-1] == other
    assert _in_stack().to_host(f'{STACK_DATA}/a/b.mp4') == f'{HOST_DATA}/a/b.mp4'
    assert _in_stack().to_host(f'{STACK_DATA}x/b.mp4') == f'{STACK_DATA}x/b.mp4'


def test_a_path_map_without_both_sides_is_refused() -> None:
    for bad in ('no-equals', '=/data', '/mnt/x='):
        with pytest.raises(par.ParityError, match='HOST=CONTAINER'):
            par.ExifToolRunner.parse(None, [bad])


def test_run_exiftool_runs_the_configured_command(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout='13.25\n', stderr='')

    monkeypatch.setattr(par.subprocess, 'run', fake_run)
    monkeypatch.setattr(par, '_runner', _in_stack())
    assert par.run_exiftool(['-ver']) == '13.25\n'
    assert seen == [['docker', 'exec', '-i', 'op-c4-api-1', 'exiftool', '-ver']]
    assert par.exiftool_version() == '13.25'


def test_reference_json_is_keyed_by_the_host_path_of_each_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    rows = json.dumps([{'SourceFile': f'{STACK_DATA}/a.jpg', 'IFD0:Model': 'M'}])
    monkeypatch.setattr(par, '_runner', _in_stack())
    monkeypatch.setattr(par, 'run_exiftool', lambda args, **kw: rows)
    assert list(par.reference_json([Path(f'{HOST_DATA}/a.jpg')])) == [f'{HOST_DATA}/a.jpg']


def test_geotag_reference_needs_the_host_exiftool_when_paths_are_mapped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(par, '_runner', _in_stack())
    photo = tmp_path / 'a.jpg'
    photo.write_bytes(b'x')
    with pytest.raises(par.ParityError, match='temporary host copy'):
        par.reference_geotag(photo, tmp_path / 'x.gpx', 0)


def test_the_result_names_the_exiftool_it_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'v.mp4').write_bytes(b'x')
    served = tmp_path / 'served.json'
    served.write_text(json.dumps({'v.mp4': {'read': {}, 'track': []}}))
    out = tmp_path / 'out.json'
    monkeypatch.setattr(par, '_runner', par.ExifToolRunner())
    monkeypatch.setattr(
        par, 'run_exiftool', lambda args, **kw: '13.25\n' if args == ['-ver'] else GPMF_JSON
    )

    code = par.main(
        [
            *('tracks', '--root', str(tmp_path), '--served', str(served), '--out', str(out)),
            *('--exiftool', 'docker exec -i op-c4-api-1 exiftool'),
            *('--exiftool-path-map', f'{tmp_path}={STACK_DATA}'),
        ]
    )

    assert code == 2  # one video is below the registered minimum
    assert json.loads(out.read_text())['exiftool_version'] == '13.25'
    assert 'exiftool 13.25' in capsys.readouterr().out
    assert par._runner.argv == ('docker', 'exec', '-i', 'op-c4-api-1', 'exiftool')
    assert par._runner.path_map == ((str(tmp_path), STACK_DATA),)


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
