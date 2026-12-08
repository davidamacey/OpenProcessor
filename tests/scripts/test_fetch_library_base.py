"""Offline tests of scripts/datasets/fetch_library_base.py on a 20-photo fake source."""

from __future__ import annotations

import io
import json
import zipfile
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from scripts.datasets import fetch_library_base as flb
from scripts.datasets._common import FetchError


if TYPE_CHECKING:
    from pathlib import Path

N = 20
NO_TIME = {3, 7}  # no capture time in the source: never selected
NO_LICENSE = {5}  # no licence record: never selected
WITH_GPS = {1, 2, 4}


def _jpeg(pid: int) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', (16, 16), (pid * 10 % 256, 40, 90)).save(buf, 'JPEG')
    return buf.getvalue()


def _exif_text(pid: int) -> str:
    lines = ['Make\tCanon', f'Date/Time Original: {2005 + pid % 4}:06:{pid:02d} 10:11:12']
    if pid in WITH_GPS:
        lines += ['GPS Latitude\t47 deg 36\' 12.0" N', 'GPS Longitude\t122 deg 19\' 48.0" W']
    return '\n'.join(lines) if pid not in NO_TIME else 'Make\tCanon'


@pytest.fixture
def source(tmp_path: Path) -> dict[str, Path]:
    src = tmp_path / 'src'
    src.mkdir()
    with zipfile.ZipFile(src / 'exif.zip', 'w') as z:
        for pid in range(1, N + 1):
            z.writestr(f'exif/0/exif{pid}.txt', _exif_text(pid))
    with zipfile.ZipFile(src / 'license.zip', 'w') as z:
        for pid in range(1, N + 1):
            if pid not in NO_LICENSE:
                z.writestr(
                    f'license/license{pid}.txt', 'http://creativecommons.org/licenses/by-nc/2.0/'
                )
    for name, rng in zip(
        flb.THUMB_ARCHIVES, (range(1, 8), range(8, 15), range(15, N + 1)), strict=True
    ):
        with zipfile.ZipFile(src / name, 'w') as z:
            for pid in rng:
                z.writestr(f'thumbs/{pid}.jpg', _jpeg(pid))
    return {p.name: p for p in src.iterdir()}


def _meta(source: dict[str, Path]):
    return flb.load_metadata(source['exif.zip'], source['license.zip'])


def test_metadata_selection_skips_missing_time_and_licence(source) -> None:
    meta = _meta(source)
    assert set(meta) == set(range(1, N + 1)) - NO_TIME - NO_LICENSE
    assert meta[1]['license'] == 'CC BY-NC 2.0'
    assert meta[1]['lat'] == pytest.approx(47.6033, abs=0.001)
    assert meta[1]['lon'] == pytest.approx(-122.33, abs=0.01)
    assert meta[2]['capture_time'] == '2007-06-02T10:11:12'
    with pytest.raises(flb.SourceShortfallError):
        flb.select_ids(meta, N)


def test_build_manifest_exif_restore_and_counts(source, tmp_path: Path) -> None:
    out = tmp_path / 'out'
    meta = _meta(source)
    ids = flb.select_ids(meta, 15)
    thumbs = [source[n] for n in flb.THUMB_ARCHIVES]
    assert flb.build(out, thumbs, meta, ids, max_seconds=60)
    rows = [json.loads(x) for x in (out / flb.MANIFEST_NAME).read_text().splitlines()]
    assert sorted(r['id'] for r in rows) == ids
    assert all(r['exif_source'] == 'metadata-restored' for r in rows)
    one = next(r for r in rows if r['id'] == 1)
    with Image.open(out / one['path']) as im:
        exif = im.getexif()
        assert exif.get_ifd(0x8769)[0x9003] == '2006:06:01 10:11:12'
        assert exif.get_ifd(0x8825)[2][0] == 47
        assert im.size == (16, 16)
    s = flb.summarize(out / flb.MANIFEST_NAME)
    assert s['count'] == 15
    assert s['capture_time_share'] == 1.0
    assert s['position_share'] == pytest.approx(3 / 15)
    assert s['years'] == ['2005', '2006', '2007', '2008']
    assert flb.format_summary(s).startswith('count=15 capture_time=100.0% position=20.0%')


def test_resume_after_cut_off_with_torn_line_and_missing_file(source, tmp_path: Path) -> None:
    out = tmp_path / 'out'
    meta = _meta(source)
    ids = flb.select_ids(meta, 15)
    thumbs = [source[n] for n in flb.THUMB_ARCHIVES]
    assert not flb.build(out, thumbs, meta, ids, max_seconds=-1)  # cut at once
    assert flb.build(out, thumbs, meta, ids[:6], max_seconds=60)
    manifest = out / flb.MANIFEST_NAME
    with manifest.open('a') as f:
        f.write('{"id": 99, "pa')  # torn write
    (out / 'images/0/2.jpg').unlink()  # entry whose file is gone
    first_hash = {
        json.loads(x)['id']: json.loads(x)['sha256'] for x in manifest.read_text().splitlines()[:-1]
    }
    assert flb.build(out, thumbs, meta, ids, max_seconds=60)
    rows = [json.loads(x) for x in manifest.read_text().splitlines()]
    assert sorted(r['id'] for r in rows) == ids  # no duplicates, no torn line
    assert all((out / r['path']).is_file() for r in rows)
    assert {r['id']: r['sha256'] for r in rows if r['id'] in first_hash} == first_hash


def test_embedded_capture_time_is_not_restored(tmp_path: Path) -> None:
    pid = 1
    meta = {pid: {'capture_time': '2006-06-01T10:11:12', 'license': 'CC BY 2.0'}}
    src = tmp_path / 't.zip'
    with zipfile.ZipFile(src, 'w') as z:
        z.writestr('1.jpg', flb.restore_exif(_jpeg(pid), meta[pid]))
    out = tmp_path / 'out'
    assert flb.build(out, [src], meta, [pid], max_seconds=60)
    row = json.loads((out / flb.MANIFEST_NAME).read_text())
    assert row['exif_source'] == 'embedded'


def test_format_mismatch_fails_closed(tmp_path: Path) -> None:
    for name, body in (
        ('exif.zip', 'Make\tCanon'),
        ('license.zip', 'creativecommons.org/licenses/by/2.0/'),
    ):
        with zipfile.ZipFile(tmp_path / name, 'w') as z:
            z.writestr('x/1.txt', body)
    with pytest.raises(FetchError, match='no capture time'):
        flb.load_metadata(tmp_path / 'exif.zip', tmp_path / 'license.zip')


def test_fetch_archives_uses_injected_fetcher(tmp_path: Path) -> None:
    seen: list[str] = []

    def fake(url: str, dest: Path):
        seen.append(url.rsplit('/', 1)[-1])
        return dest

    thumbs, exif, lic = flb.fetch_archives('http://x', tmp_path, fake)
    assert sorted(seen) == sorted([flb.EXIF_ARCHIVE, flb.LICENSE_ARCHIVE, *flb.THUMB_ARCHIVES])
    assert exif.name == 'exif.zip'
    assert len(thumbs) == 3
    assert lic.name == 'license.zip'


def test_disk_check_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match='free'):
        flb.check_disk(tmp_path, 10**9)


REAL_EXIF = '-Make\nCanon\n-Date and Time (Original)\n2008:05:01 10:11:12\n-GPS Latitude\n47 deg 36\' 12.0" N\n-GPS Longitude\n122 deg 19\' 48.0" W\n'


def test_parse_exif_text_two_line_real_format() -> None:
    got = flb.parse_exif_text(REAL_EXIF)
    assert got['capture_time'] == '2008-05-01T10:11:12'
    assert got['lat'] == pytest.approx(47.60333, abs=1e-4)
    assert got['lon'] == pytest.approx(-122.33, abs=1e-3)


def test_load_metadata_skips_photo_id_zero(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / 'exif.zip', 'w') as z:
        for pid in (0, 1):
            z.writestr(f'exif/0/exif{pid}.txt', REAL_EXIF)
    with zipfile.ZipFile(tmp_path / 'license.zip', 'w') as z:
        for pid in (0, 1):
            z.writestr(
                f'license/license{pid}.txt', 'http://creativecommons.org/licenses/by-nc/2.0/'
            )
    meta = flb.load_metadata(tmp_path / 'exif.zip', tmp_path / 'license.zip')
    assert sorted(meta) == [1]
