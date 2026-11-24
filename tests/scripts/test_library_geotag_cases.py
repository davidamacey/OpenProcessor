"""The GPX geotag case builder: times inside the track, positions stated from the track itself."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from scripts.bench import library_geotag_cases as cases_mod
from scripts.bench.library_metadata_parity import ParityError


if TYPE_CHECKING:
    from pathlib import Path

GPX = """<gpx><trk><trkseg>
<trkpt lat="10.0" lon="20.0"><time>2019-11-18T23:42:08.500Z</time></trkpt>
<trkpt lat="12.0" lon="24.0"><time>2019-11-18T23:42:12.500Z</time></trkpt>
<trkpt lat="12.0" lon="30.0"><time>2019-11-18T23:42:20.500Z</time></trkpt>
</trkseg></trk></gpx>"""


def _points() -> list[dict[str, object]]:
    return cases_mod.parse_gpx(GPX)


def test_photo_times_are_whole_seconds_inside_the_track() -> None:
    times = cases_mod.photo_times(_points(), 5)
    assert len(times) == 5
    assert all(t.microsecond == 0 for t in times)
    assert times[0] >= datetime(2019, 11, 18, 23, 42, 9, tzinfo=UTC)
    assert times[-1] <= datetime(2019, 11, 18, 23, 42, 20, tzinfo=UTC)


def test_the_expected_position_is_the_line_between_the_fixes_around_the_time() -> None:
    mid = cases_mod.expected_position(
        _points(), datetime(2019, 11, 18, 23, 42, 10, 500000, tzinfo=UTC)
    )
    assert (mid['lat'], mid['lon']) == pytest.approx((11.0, 22.0))
    late = cases_mod.expected_position(
        _points(), datetime(2019, 11, 18, 23, 42, 16, 500000, tzinfo=UTC)
    )
    assert (late['lat'], late['lon']) == pytest.approx((12.0, 27.0))
    with pytest.raises(ParityError, match='outside'):
        cases_mod.expected_position(_points(), datetime(2020, 1, 1, tzinfo=UTC))


def test_a_track_without_room_for_photos_is_refused() -> None:
    first = _points()[0]
    with pytest.raises(ParityError):
        cases_mod.photo_times([first, dict(first)], 3)


def test_build_copies_stamps_and_writes_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / 'src'
    src.mkdir()
    for i in range(4):
        (src / f'p{i}.jpg').write_bytes(b'x')
    stamped: list[str] = []

    def fake_exiftool(args: list[str], **_: object) -> str:
        if args[0] == '-p':
            return GPX
        stamped.append(next(a for a in args if a.startswith('-DateTimeOriginal=')))
        return ''

    monkeypatch.setattr(cases_mod, 'run_exiftool', fake_exiftool)
    out = tmp_path / 'out'
    built = cases_mod.build(tmp_path / 'v.mp4', src, out, 4, tmp_path / 'gpx.fmt')
    saved = json.loads((out / 'cases.json').read_text())
    assert saved == built
    assert [c['file'] for c in saved] == [f'geotag_00{i}.jpg' for i in range(4)]
    assert all((out / 'photos' / c['file']).is_file() for c in saved)
    assert len(stamped) == 4
    assert (out / 'track.gpx').read_text() == GPX
    assert all(set(c['expected']) == {'lat', 'lon'} for c in saved)
