"""The parity harness checks a refused picture with a second decoder before it counts the file as not
served by design (``scripts/bench/library_picture_check.py``)."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from scripts.bench import library_picture_check as check


def _jpeg() -> bytes:
    out = io.BytesIO()
    Image.new('RGB', (40, 24), (200, 30, 90)).save(out, 'JPEG', quality=80)
    return out.getvalue()


def _leaf_damaged(data: bytes) -> bytes:
    """What the Leaf ``.MOS`` previews carry: the DC Huffman table's symbol ``0x0A`` read ``0x20``
    (every line feed of the file was lost), which libjpeg refuses as a bogus table."""
    blob = bytearray(data)
    at = 2
    while blob[at] == 0xFF:
        marker, length = blob[at + 1], int.from_bytes(blob[at + 2 : at + 4], 'big')
        if marker == 0xC4 and blob[at + 4] >> 4 == 0:  # a DC table
            counts = blob[at + 5 : at + 21]
            symbols = at + 21
            assert 10 in blob[symbols : symbols + sum(counts)]
            blob[symbols + list(blob[symbols:]).index(10)] = 0x20
            return bytes(blob)
        at += 2 + length
    raise AssertionError('no DC table')


def test_pillow_decodes_a_good_jpeg_and_refuses_the_damaged_ones() -> None:
    good = _jpeg()
    assert check.decodes(good)
    assert not check.decodes(_leaf_damaged(good))
    assert not check.decodes(good[: len(good) // 2]), 'a truncated picture is no picture'
    assert not check.decodes(b'not a picture at all')


def test_a_file_on_disk_is_decoded_as_a_whole(tmp_path: Path) -> None:
    good, bad = tmp_path / 'a.tif', tmp_path / 'b.tif'
    Image.new('RGB', (8, 8)).save(good, 'TIFF')
    bad.write_bytes(good.read_bytes()[:40])
    assert check.decodes(good)
    assert not check.decodes(bad)


def test_the_largest_picture_the_reference_lists_is_the_one_checked() -> None:
    row = {
        'SourceFile': 'x',
        'IFD0:ThumbnailImage': '(Binary data 900 bytes, use -b option to extract)',
        'SubIFD:PreviewImage': '(Binary data 5000 bytes, use -b option to extract)',
        'Leaf:OtherImage': '(Binary data 7000 bytes, use -b option to extract)',
        'IFD0:PreviewImage': '(Binary data 0 bytes, use -b option to extract)',
        'File:FileType': 'MOS',
    }
    assert check.largest_picture_tag(row) == 'Leaf:OtherImage'
    assert check.largest_picture_tag({'File:FileType': 'TIFF'}) is None


def test_a_refusal_is_verified_only_when_pillow_cannot_read_the_picture_either(
    tmp_path: Path,
) -> None:
    good = _jpeg()
    listed = '(Binary data 123 bytes, use -b option to extract)'
    reference = {
        '/lib/leaf.mos': {'Leaf:PreviewImage': listed},
        '/lib/fine.dng': {'SubIFD:PreviewImage': listed},
        '/lib/odd.sti': {'File:FileType': 'TIFF'},
    }
    pictures = {'/lib/leaf.mos': _leaf_damaged(good), '/lib/fine.dng': good}
    asked: list[tuple[str, str]] = []

    def read_tag(path: Path, tag: str) -> bytes:
        asked.append((str(path), tag))
        return pictures[str(path)]

    odd = tmp_path / 'odd.sti'
    odd.write_bytes(b'MM\x00*' + b'\x00' * 20)
    reference[str(odd)] = reference.pop('/lib/odd.sti')

    refused = [Path('/lib/leaf.mos'), Path('/lib/fine.dng'), odd, Path('/lib/unknown.mos')]
    verified = check.verified_undecodable(refused, reference, read_tag)

    assert verified == {'/lib/leaf.mos', str(odd)}, 'a picture Pillow reads stays a failure'
    assert ('/lib/leaf.mos', 'Leaf:PreviewImage') in asked
    assert ('/lib/fine.dng', 'SubIFD:PreviewImage') in asked
    assert not any(path == str(odd) for path, _ in asked), 'a TIFF is read as the file it is'
