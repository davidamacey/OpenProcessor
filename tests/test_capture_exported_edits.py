"""A sidecar OpenProcessor exported is not a read value: the capture reader keeps its values apart.

A sidecar another tool wrote (Lightroom, darktable) is merged into the read values and beats the
embedded ones, field by field (the XMP sidecar convention). One OpenProcessor wrote holds a person's
edits: the reader leaves the file's own values alone and returns the sidecar's in ``exported_edits``,
which another library imports as claims. Rust holds the same rule through ``capture_cases.json``.
"""

from __future__ import annotations

from typing import Any

from src.domain.capture_metadata import parse_capture


ORIGIN = '6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11'
EMBEDDED: dict[str, Any] = {
    'ExifIFD:DateTimeOriginal': '2019:05:06 07:08:09',
    'ExifIFD:OffsetTimeOriginal': '+01:00',
    'IFD0:Make': 'Canon',
    'XMP-dc:Title': 'embedded title',
}
OURS: dict[str, Any] = {
    'XMP-xmp:CreatorTool': 'OpenProcessor',
    'XMP-xmp:Identifier': f'openprocessor:{ORIGIN}',
    'XMP-exif:DateTimeOriginal': '2020:01:02 03:04:05+02:00',
    'XMP-exif:GPSLatitude': 48.5,
    'XMP-exif:GPSLongitude': -122.25,
    'Composite:GPSAltitude': 12.5,
    'XMP-dc:Title': 'Sunset',
    'XMP-dc:Description': 'Line one\nline two',
    'XMP-dc:Subject': ['Pier', 'Trip'],
    'XMP-lr:HierarchicalSubject': ['Places|Coast|Pier'],
}


def test_the_values_of_an_exported_sidecar_are_edits_not_read_values() -> None:
    meta = parse_capture(EMBEDDED, OURS)
    assert meta.taken_local == '2019-05-06T07:08:09'
    assert meta.time_source == 'exif_original'
    assert meta.title == 'embedded title'
    assert meta.location is None
    assert meta.keywords_read == ()
    assert meta.exported_edits == {
        'origin': ORIGIN,
        'taken_local': '2020-01-02T03:04:05',
        'offset_minutes': 120,
        'lat': 48.5,
        'lon': -122.25,
        'altitude_m': 12.5,
        'title': 'Sunset',
        'caption': 'Line one\nline two',
        'keywords': ['Places/Coast/Pier', 'Trip'],
    }


def test_a_photo_with_no_embedded_metadata_stays_unread_beside_an_exported_sidecar() -> None:
    meta = parse_capture({}, OURS)
    assert meta.exif_status == 'absent'
    assert meta.taken_local is None
    assert meta.exported_edits is not None


def test_a_sidecar_another_tool_wrote_still_beats_the_embedded_values() -> None:
    foreign = {**OURS, 'XMP-xmp:CreatorTool': 'Adobe Lightroom 13', 'XMP-xmp:Identifier': 'x'}
    meta = parse_capture(EMBEDDED, foreign)
    assert meta.title == 'Sunset'
    assert meta.taken_local == '2020-01-02T03:04:05'
    assert meta.exported_edits is None


def test_a_sidecar_with_no_maker_is_a_foreign_one() -> None:
    meta = parse_capture(EMBEDDED, {'XMP-dc:Title': 'Sunset'})
    assert meta.title == 'Sunset'
    assert meta.exported_edits is None


def test_the_maker_alone_is_no_edit_and_a_file_without_a_sidecar_has_none() -> None:
    marker = {
        'XMP-xmp:CreatorTool': 'OpenProcessor',
        'XMP-xmp:Identifier': f'openprocessor:{ORIGIN}',
    }
    assert parse_capture(EMBEDDED, marker).exported_edits is None
    assert parse_capture(EMBEDDED).exported_edits is None


def test_a_sidecar_that_names_no_library_has_no_origin() -> None:
    meta = parse_capture({}, {'XMP-xmp:CreatorTool': 'OpenProcessor', 'XMP-dc:Title': 'T'})
    assert meta.exported_edits is not None
    assert meta.exported_edits['origin'] is None
    assert meta.exported_edits['title'] == 'T'


def test_an_unplaced_or_undated_sidecar_leaves_those_edits_empty() -> None:
    meta = parse_capture({}, {'XMP-xmp:CreatorTool': 'OpenProcessor', 'XMP-dc:Subject': 'solo'})
    assert meta.exported_edits is not None
    assert meta.exported_edits['taken_local'] is None
    assert meta.exported_edits['lat'] is None
    assert meta.exported_edits['keywords'] == ['solo']
