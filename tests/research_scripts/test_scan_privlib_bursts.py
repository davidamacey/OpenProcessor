"""R0: the burst and Live Photo grouping of the private-library scan, on hand-made rows."""

from __future__ import annotations

import json
import shutil
import struct
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from scripts.research import scan_privlib_bursts as scan


if TYPE_CHECKING:
    from pathlib import Path


def _line(directory: str, name: str, **tags: str) -> str:
    return '\t'.join([directory, name, *[tags.get(t, '-') for t in scan.TAGS]])


def test_parse_line_joins_the_path_and_drops_missing_tags() -> None:
    row = scan.parse_line(_line('/d', 'a.heic', BurstUUID='B1', Make='Apple'))
    assert row == {'path': '/d/a.heic', 'BurstUUID': 'B1', 'Make': 'Apple'}
    assert scan.parse_line('too\tfew') is None
    assert scan.parse_line('-\t-' + '\t-' * len(scan.TAGS)) is None


def _rows(*lines: str) -> list[dict[str, str]]:
    return [r for ln in lines if (r := scan.parse_line(ln))]


def test_bursts_need_two_photos_and_are_in_time_order() -> None:
    rows = _rows(
        _line('/d', 'b.heic', BurstUUID='X', DateTimeOriginal='2026:01:01 10:00:02'),
        _line('/d', 'a.heic', BurstUUID='X', DateTimeOriginal='2026:01:01 10:00:01'),
        _line('/d', 'c.heic', BurstUUID='Y', DateTimeOriginal='2026:01:01 11:00:00'),
        _line('/d', 'd.heic'),
    )
    groups = scan.group_bursts(rows)
    assert list(groups) == ['X']
    assert [r['path'] for r in groups['X']] == ['/d/a.heic', '/d/b.heic']


def test_live_photo_pairs_match_by_content_identifier() -> None:
    rows = _rows(
        _line('/d', 'a.heic', ContentIdentifier='C1'),
        _line('/d', 'a.mov', ContentIdentifier='C1'),
        _line('/d', 'b.jpg', ContentIdentifier='C2'),
        _line('/d', 'z.MOV', ContentIdentifier='C3'),
        _line('/d', 'n.heic'),
    )
    pairs, counts = scan.pair_live_photos(rows)
    assert pairs == [('/d/a.heic', '/d/a.mov')]
    assert counts['paired'] == 1
    assert counts['image_ids_without_movie'] == 1
    assert counts['movie_ids_without_image'] == 1


def test_summary_holds_numbers_only() -> None:
    rows = _rows(
        _line('/private/place', 'a.heic', BurstUUID='X'),
        _line('/private/place', 'b.heic', BurstUUID='X'),
    )
    bursts = scan.group_bursts(rows)
    _, counts = scan.pair_live_photos(rows)
    text = json.dumps(scan.summary(rows, bursts, counts))
    assert 'private' not in text
    assert json.loads(text)['burst_groups_of_2_or_more'] == 1


def _apple_maker_note(burst_id: str, content_id: str) -> bytes:
    """An Apple maker note (header ``Apple iOS`` + big-endian IFD) with BurstUUID and
    ContentIdentifier; offsets are relative to the start of the note."""
    header = b'Apple iOS\x00\x00\x01MM'
    burst, content = burst_id.encode() + b'\0', content_id.encode() + b'\0'
    data_at = len(header) + 2 + 12 * 2 + 4
    entries = struct.pack('>HHII', 0x000B, 2, len(burst), data_at)
    entries += struct.pack('>HHII', 0x0011, 2, len(content), data_at + len(burst))
    return header + struct.pack('>H', 2) + entries + struct.pack('>I', 0) + burst + content


@pytest.mark.skipif(shutil.which('exiftool') is None, reason='exiftool is not installed')
def test_scan_reads_the_apple_maker_note_tags(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[0x010F] = 'Apple'
    sub = exif.get_ifd(0x8769)
    sub[0x927C] = _apple_maker_note('11111111-2222-3333-4444-555555555555', 'AAAAAAAA-BBBB')
    sub[0x9003] = '2026:01:01 10:00:00'
    Image.new('RGB', (8, 8)).save(tmp_path / 'fixture.jpg', exif=exif)
    _, text, bad = scan.scan_folder(tmp_path)
    rows = _rows(*text.splitlines())
    assert bad == 0
    assert [(r.get('BurstUUID'), r.get('ContentIdentifier')) for r in rows] == [
        ('11111111-2222-3333-4444-555555555555', 'AAAAAAAA-BBBB')
    ]
