"""parse_capture: one case per parse rule (research spatial plan 5.1, CM-1).

The input is the dictionary ExifTool prints for ``-json -n -G`` (numbers for numeric tags, signed
decimal GPS in ``Composite:``), so these cases are the shapes the real binary produces; the
real-binary check lives in ``tests/curation/test_capture_exiftool.py``.
"""

from __future__ import annotations

from typing import Any, get_args

import pytest

from src.domain.capture_metadata import (
    EXIFTOOL_TAGS,
    FILE_ERROR_KEY,
    OFFSET_SOURCE_LABELS,
    PARSER_VERSION,
    SIDECAR_TAGS,
    TIME_SOURCE_LABELS,
    OffsetSource,
    TimeSource,
    parse_capture,
    serial_suffix,
    unknown_capture,
)


CLEAN: dict[str, Any] = {
    'ExifIFD:DateTimeOriginal': '2024:03:05 14:22:11',
    'ExifIFD:OffsetTimeOriginal': '+01:00',
    'ExifIFD:SubSecTimeOriginal': 50,
    'IFD0:Make': ' Acme ',
    'IFD0:Model': 'Cam1',
    'IFD0:Orientation': 6,
    'ExifIFD:FocalLength': 35,
    'ExifIFD:FocalLengthIn35mmFormat': 52,
    'Composite:GPSLatitude': -47.5,
    'Composite:GPSLongitude': 8.25,
    'Composite:GPSAltitude': 410,
    'GPS:GPSHPositioningError': 4,
    'GPS:GPSImgDirection': 90.5,
}


def test_a_clean_header_parses() -> None:
    cap = parse_capture(CLEAN)
    assert cap.exif_status == 'ok'
    assert cap.parser == PARSER_VERSION
    assert cap.taken_local == '2024-03-05T14:22:11.50'
    assert cap.taken_utc == '2024-03-05T13:22:11.50'
    assert (cap.offset_minutes, cap.offset_source) == (60, 'exif_offset')
    assert (cap.time_source, cap.time_precision) == ('exif_original', 'subsecond')
    assert (cap.camera_make, cap.camera_model, cap.orientation) == ('Acme', 'Cam1', 6)
    assert (cap.focal_length_mm, cap.focal_length_35mm) == (35.0, 52.0)
    assert cap.has_location
    assert cap.location is not None
    assert (cap.location.latitude, cap.location.longitude) == (-47.5, 8.25)
    assert (cap.location.altitude_m, cap.location.accuracy_m) == (410.0, 4.0)
    assert cap.location.heading_deg == 90.5


def test_an_empty_dict_is_absent_not_an_error() -> None:
    cap = parse_capture({'SourceFile': 'x.jpg'})
    assert cap.exif_status == 'absent'
    assert cap.taken_local is None
    assert cap.location is None


def test_modify_date_is_never_capture_time() -> None:
    cap = parse_capture({'EXIF:ModifyDate': '2025:01:01 00:00:00', 'IFD0:Make': 'Acme'})
    assert (cap.taken_local, cap.taken_utc, cap.time_source) == (None, None, 'none')
    assert cap.exif_status == 'ok'


def test_digitized_time_is_the_fallback_with_its_own_offset() -> None:
    cap = parse_capture(
        {'ExifIFD:CreateDate': '2024:03:05 10:00:00', 'ExifIFD:OffsetTimeDigitized': '-05:00'}
    )
    assert cap.time_source == 'exif_digitized'
    assert (cap.taken_local, cap.taken_utc) == ('2024-03-05T10:00:00', '2024-03-05T15:00:00')


def test_the_offset_is_not_taken_from_the_digitized_tag_for_the_original_time() -> None:
    cap = parse_capture(
        {'ExifIFD:DateTimeOriginal': '2024:03:05 10:00:00', 'ExifIFD:OffsetTimeDigitized': '+09:00'}
    )
    assert (cap.offset_minutes, cap.taken_utc, cap.offset_source) == (None, None, 'none')


def test_the_offset_comes_from_the_gps_utc_delta_rounded_to_15_minutes() -> None:
    cap = parse_capture(
        {
            'ExifIFD:DateTimeOriginal': '2024:03:05 14:22:11',
            'GPS:GPSDateStamp': '2024:03:05',
            'GPS:GPSTimeStamp': '09:00:30',
        }
    )
    assert (cap.offset_minutes, cap.offset_source) == (315, 'gps_utc_delta')
    assert cap.taken_utc == '2024-03-05T09:07:11'


def test_a_gps_delta_outside_the_zone_range_is_no_offset() -> None:
    cap = parse_capture(
        {
            'ExifIFD:DateTimeOriginal': '2024:03:05 14:22:11',
            'GPS:GPSDateStamp': '2024:03:04',
            'GPS:GPSTimeStamp': '01:00:00',
        }
    )
    assert (cap.offset_minutes, cap.taken_utc, cap.offset_source) == (None, None, 'none')
    assert cap.taken_local == '2024-03-05T14:22:11'


@pytest.mark.parametrize('offset', ['+15:00', '-12:30', 'Z', '1:00', '+01:75', 3600, None])
def test_an_out_of_range_or_garbled_offset_tag_is_no_offset(offset: Any) -> None:
    cap = parse_capture(
        {'ExifIFD:DateTimeOriginal': '2024:03:05 14:22:11', 'ExifIFD:OffsetTimeOriginal': offset}
    )
    assert (cap.offset_minutes, cap.taken_utc) == (None, None)
    assert cap.taken_local == '2024-03-05T14:22:11'


def test_gps_time_alone_is_the_capture_instant_in_utc() -> None:
    cap = parse_capture({'GPS:GPSDateStamp': '2024:03:05', 'GPS:GPSTimeStamp': '13:22:09'})
    assert (cap.time_source, cap.taken_utc, cap.taken_local) == (
        'gps_utc',
        '2024-03-05T13:22:09',
        None,
    )


@pytest.mark.parametrize(
    'bad', ['0000:00:00 00:00:00', '2024:13:40 99:99:99', 'yesterday', 20240305, '', ' ']
)
def test_a_malformed_date_is_malformed_status_never_an_error(bad: Any) -> None:
    cap = parse_capture({'ExifIFD:DateTimeOriginal': bad, 'IFD0:Make': 'Acme'})
    assert cap.exif_status == 'malformed'
    assert (cap.taken_local, cap.taken_utc, cap.time_source) == (None, None, 'none')
    assert cap.camera_make == 'Acme'


@pytest.mark.parametrize(
    ('lat', 'lon'), [(0, 0), (91, 10), (-91, 10), (10, 181), (10, -181), ('x', 3), (None, None)]
)
def test_zero_zero_and_out_of_range_coordinates_are_no_location(lat: Any, lon: Any) -> None:
    cap = parse_capture({'Composite:GPSLatitude': lat, 'Composite:GPSLongitude': lon})
    assert cap.location is None
    assert not cap.has_location


def test_a_void_gps_fix_is_no_location() -> None:
    cap = parse_capture(
        {'Composite:GPSLatitude': 10.0, 'Composite:GPSLongitude': 20.0, 'GPS:GPSStatus': 'V'}
    )
    assert cap.location is None


def test_a_garbled_optional_tag_is_none_for_that_field_only() -> None:
    cap = parse_capture(
        {
            **CLEAN,
            'ExifIFD:FocalLength': 'n/a',
            'IFD0:Orientation': 99,
            'ExifIFD:SubSecTimeOriginal': 'abc',
            'GPS:GPSImgDirection': 400,
            'GPS:GPSHPositioningError': -1,
        }
    )
    assert (cap.focal_length_mm, cap.orientation) == (None, None)
    assert cap.time_precision == 'second'
    assert cap.taken_local == '2024-03-05T14:22:11'
    assert cap.location is not None
    assert (cap.location.heading_deg, cap.location.accuracy_m) == (None, None)


def test_long_text_is_cut_and_control_characters_dropped() -> None:
    cap = parse_capture({'IFD0:Make': 'A' * 300, 'IFD0:Model': 'Cam\x00\x01'})
    assert cap.camera_make == 'A' * 128
    assert cap.camera_model == 'Cam'


def test_unrequested_tags_are_ignored() -> None:
    cap = parse_capture({'File:FileName': 'x.jpg', 'File:FileComment': 'secret'})
    assert cap.exif_status == 'absent'


def test_an_outage_capture_has_no_parser_stamp() -> None:
    cap = unknown_capture()
    assert (cap.exif_status, cap.parser, cap.location) == ('unknown', None, None)


def test_a_file_exiftool_reports_an_error_for_is_malformed() -> None:
    assert parse_capture({'ExifTool:Error': 'File format error'}).exif_status == 'malformed'
    cap = parse_capture({'ExifTool:Error': 'File format error', 'IFD0:Make': 'Acme'})
    assert (cap.exif_status, cap.camera_make) == ('malformed', 'Acme')


# ---------------------------------------------------------------- version 2 (capture@2)


def test_the_parser_stamp_is_version_six_and_keys_are_family_one() -> None:
    # capture@3 added the named face regions, capture@4 the 360 projection, capture@5 the content identifier, capture@6 the HDR kind
    assert PARSER_VERSION == 'capture@6'
    assert all(':' in key for key in EXIFTOOL_TAGS)
    assert not any(key.startswith('EXIF:') for key in EXIFTOOL_TAGS)


def test_the_old_family_zero_keys_are_not_read() -> None:
    cap = parse_capture({'EXIF:DateTimeOriginal': '2024:03:05 14:22:11', 'EXIF:Make': 'Acme'})
    assert cap.exif_status == 'absent'


def test_gps_extras_speed_direction_reference_datum() -> None:
    cap = parse_capture(
        {
            'Composite:GPSLatitude': 10.0,
            'Composite:GPSLongitude': 20.0,
            'Composite:GPSAltitude': -12.5,
            'GPS:GPSImgDirection': 10,
            'GPS:GPSImgDirectionRef': 'M',
            'GPS:GPSSpeed': 36,
            'GPS:GPSSpeedRef': 'K',
            'GPS:GPSMapDatum': ' WGS-84 ',
        }
    )
    place = cap.location
    assert place is not None
    assert place.altitude_m == -12.5
    assert (place.direction_ref, place.datum) == ('M', 'WGS-84')
    assert place.speed_mps == pytest.approx(10.0)


@pytest.mark.parametrize(
    ('speed', 'ref', 'mps'),
    [(36, 'K', 10.0), (10, 'M', 4.4704), (10, 'N', 5.14444444), (0, 'K', 0.0)],
)
def test_speed_is_converted_to_metres_per_second(speed: float, ref: str, mps: float) -> None:
    cap = parse_capture(
        {
            'Composite:GPSLatitude': 1.0,
            'Composite:GPSLongitude': 2.0,
            'GPS:GPSSpeed': speed,
            'GPS:GPSSpeedRef': ref,
        }
    )
    assert cap.location is not None
    assert cap.location.speed_mps == pytest.approx(mps)


@pytest.mark.parametrize(
    ('speed', 'ref'),
    [(-1, 'K'), (5, None), (5, 'X'), ('fast', 'K'), (None, 'K'), (float('inf'), 'K')],
)
def test_a_speed_without_a_known_unit_or_below_zero_is_none(speed: Any, ref: Any) -> None:
    cap = parse_capture(
        {
            'Composite:GPSLatitude': 1.0,
            'Composite:GPSLongitude': 2.0,
            'GPS:GPSSpeed': speed,
            'GPS:GPSSpeedRef': ref,
        }
    )
    assert cap.location is not None
    assert cap.location.speed_mps is None


@pytest.mark.parametrize(
    ('ref', 'kept'), [('T', 'T'), ('m', 'M'), (' t ', 'T'), ('X', None), (3, None)]
)
def test_direction_reference_is_true_or_magnetic_only(ref: Any, kept: str | None) -> None:
    cap = parse_capture(
        {'Composite:GPSLatitude': 1.0, 'Composite:GPSLongitude': 2.0, 'GPS:GPSImgDirectionRef': ref}
    )
    assert cap.location is not None
    assert cap.location.direction_ref == kept


def test_serial_prefers_the_exif_tag_then_maker_note_tags_in_order() -> None:
    assert (
        parse_capture({'ExifIFD:SerialNumber': ' SN-1 ', 'Canon:SerialNumber': 'X'}).camera_serial
        == 'SN-1'
    )
    assert (
        parse_capture({'Nikon:SerialNumber': 'N9', 'Canon:SerialNumber': 'C1'}).camera_serial
        == 'C1'
    )
    assert parse_capture({'Panasonic:InternalSerialNumber': 'P7'}).camera_serial == 'P7'
    assert (
        parse_capture({'ExifIFD:SerialNumber': '', 'Sony:SerialNumber': 'S3'}).camera_serial == 'S3'
    )
    assert parse_capture({'ExifIFD:SerialNumber': 123456}).camera_serial == '123456'


def test_software_title_and_caption_take_the_first_non_empty_source() -> None:
    cap = parse_capture(
        {
            'IFD0:Software': ' Editor 1.0 ',
            'XMP-dc:Title': '',
            'IPTC:ObjectName': 'Object name',
            'IFD0:ImageDescription': 'Plain description',
            'IPTC:Caption-Abstract': 'IPTC caption',
        }
    )
    assert cap.exif_status == 'ok'
    assert (cap.software, cap.title, cap.caption) == (
        'Editor 1.0',
        'Object name',
        'IPTC caption',
    )
    both = parse_capture({'XMP-dc:Title': 'XMP title', 'IPTC:ObjectName': 'Object name'})
    assert both.title == 'XMP title'


def test_a_caption_keeps_line_breaks_but_drops_other_control_characters() -> None:
    cap = parse_capture({'XMP-dc:Description': '  Line one\r\nLine two\x00\x07\n  '})
    assert cap.caption == 'Line one\nLine two'


def test_text_lengths_are_cut() -> None:
    cap = parse_capture(
        {'XMP-dc:Title': 'T' * 400, 'XMP-dc:Description': 'D' * 5000, 'IFD0:Software': 'S' * 400}
    )
    assert (len(cap.title or ''), len(cap.caption or ''), len(cap.software or '')) == (
        256,
        2000,
        128,
    )


def test_keywords_are_the_flat_lists_then_the_leaves_of_hierarchies_without_repeats() -> None:
    cap = parse_capture(
        {
            'XMP-dc:Subject': ['cat', ' Dog ', ''],
            'IPTC:Keywords': 'bird',
            'XMP-lr:HierarchicalSubject': ['Animals|Cat', 'Animals|Pets|Fish', 'plain'],
        }
    )
    assert cap.keywords_read == ('cat', 'Dog', 'bird', 'Fish', 'plain')


def test_keywords_that_repeat_ignoring_case_are_kept_once_and_are_bounded() -> None:
    cap = parse_capture({'XMP-dc:Subject': ['Cat', 'cat', 'CAT']})
    assert cap.keywords_read == ('Cat',)
    many = parse_capture({'XMP-dc:Subject': [f'k{i}' for i in range(500)]})
    assert len(many.keywords_read) == 200


def test_numbers_are_keywords_too_because_exiftool_prints_digits_as_numbers() -> None:
    assert parse_capture({'IPTC:Keywords': [2024, 'trip']}).keywords_read == ('2024', 'trip')


def test_ratings_are_ignored() -> None:
    cap = parse_capture({'XMP-xmp:Rating': 5, 'IFD0:Rating': 4, 'IFD0:RatingPercent': 99})
    assert cap.exif_status == 'absent'


def test_a_photo_without_the_new_tags_has_empty_new_fields() -> None:
    cap = parse_capture(CLEAN)
    assert (cap.camera_serial, cap.software, cap.title, cap.caption) == (None, None, None, None)
    assert cap.keywords_read == ()
    assert cap.location is not None
    assert (cap.location.speed_mps, cap.location.direction_ref, cap.location.datum) == (
        None,
        None,
        None,
    )


def test_gps_datetime_composite_is_the_gps_clock_when_the_stamps_are_missing() -> None:
    cap = parse_capture(
        {
            'ExifIFD:DateTimeOriginal': '2024:03:05 14:22:11',
            'Composite:GPSDateTime': '2024:03:05 13:22:11Z',
        }
    )
    assert (cap.offset_minutes, cap.offset_source) == (60, 'gps_utc_delta')


def test_serial_suffix_is_the_last_four_characters() -> None:
    assert serial_suffix('ABCDEF123456') == '3456'
    assert serial_suffix('ab') == 'ab'
    assert serial_suffix(None) is None
    assert serial_suffix('') is None


def test_the_label_dicts_cover_every_source_value() -> None:
    assert set(TIME_SOURCE_LABELS) == set(get_args(TimeSource))
    assert set(OFFSET_SOURCE_LABELS) == set(get_args(OffsetSource))
    assert 'container' in TIME_SOURCE_LABELS
    assert {'container_offset', 'make_table', 'track_utc_delta', 'user'} <= set(
        OFFSET_SOURCE_LABELS
    )


# XMP sidecars beside a source-folder photo

SIDE_DATE = 'XMP-exif:DateTimeOriginal'
SIDECAR: dict[str, Any] = {
    SIDE_DATE: '2024:06:01 09:30:00+02:00',
    'XMP-tiff:Make': 'Side Maker',
    'XMP-tiff:Model': 'Side Model',
    'XMP-aux:Lens': 'Side Lens',
    'XMP-tiff:Orientation': 3,
    'XMP-xmp:CreatorTool': 'Side Tool 3',
    'XMP-dc:Title': 'Side title',
    'XMP-dc:Description': 'Side caption',
    'XMP-dc:Subject': ['sidekw'],
    'XMP-lr:HierarchicalSubject': ['A|B'],
    'XMP-exif:GPSLatitude': 10.5,
    'XMP-exif:GPSLongitude': -20.25,
    'Composite:GPSAltitude': -3.0,
}


def test_the_sidecar_value_wins_over_the_embedded_one_field_by_field() -> None:
    cap = parse_capture(CLEAN, SIDECAR)
    assert (cap.taken_local, cap.taken_utc, cap.offset_minutes) == (
        '2024-06-01T09:30:00',
        '2024-06-01T07:30:00',
        120,
    )
    assert (cap.time_source, cap.offset_source, cap.time_precision) == (
        'sidecar',
        'exif_offset',
        'second',
    )
    assert (cap.camera_make, cap.camera_model, cap.lens_model, cap.orientation) == (
        'Side Maker',
        'Side Model',
        'Side Lens',
        3,
    )
    assert (cap.software, cap.title, cap.caption) == ('Side Tool 3', 'Side title', 'Side caption')
    assert cap.keywords_read == ('sidekw', 'B')
    assert cap.location is not None
    assert (cap.location.latitude, cap.location.longitude, cap.location.altitude_m) == (
        10.5,
        -20.25,
        -3.0,
    )
    assert cap.exif_status == 'ok'
    # a field the sidecar does not have stays the embedded one
    assert (cap.focal_length_mm, cap.focal_length_35mm) == (35.0, 52.0)


def test_a_field_missing_from_the_sidecar_keeps_the_embedded_value() -> None:
    embedded = {**CLEAN, 'XMP-dc:Title': 'Embedded title', 'IPTC:Keywords': ['emb']}
    cap = parse_capture(embedded, {'XMP-tiff:Make': 'Side Maker'})
    assert cap.camera_make == 'Side Maker'
    assert (cap.camera_model, cap.title, cap.keywords_read) == ('Cam1', 'Embedded title', ('emb',))
    assert (cap.taken_local, cap.time_source) == ('2024-03-05T14:22:11.50', 'exif_original')
    assert cap.location == parse_capture(embedded).location


def test_no_sidecar_or_an_empty_one_changes_nothing() -> None:
    plain = parse_capture(CLEAN)
    assert parse_capture(CLEAN, None) == plain
    assert parse_capture(CLEAN, {}) == plain
    assert parse_capture(CLEAN, {'XMP-x:XMPToolkit': 'Image::ExifTool'}) == plain
    assert parse_capture(CLEAN, {'ExifTool:Error': 'File format error'}) == plain


def test_a_sidecar_date_without_an_offset_replaces_the_embedded_time_wholly() -> None:
    cap = parse_capture(CLEAN, {'XMP-xmp:CreateDate': '2024:06:01 09:30:00.5'})
    assert (cap.taken_local, cap.taken_utc, cap.offset_minutes) == (
        '2024-06-01T09:30:00.5',
        None,
        None,
    )
    assert (cap.time_source, cap.offset_source, cap.time_precision) == (
        'sidecar',
        'none',
        'subsecond',
    )


def test_sidecar_dates_are_taken_in_order_and_garbled_ones_skipped() -> None:
    cap = parse_capture(
        {},
        {
            SIDE_DATE: 'not a date',
            'XMP-xmp:CreateDate': '2024:06:01',
            'XMP-photoshop:DateCreated': '2024:06:01 09:30:00-05:00',
        },
    )
    assert (cap.taken_utc, cap.offset_minutes, cap.time_source) == (
        '2024-06-01T14:30:00',
        -300,
        'sidecar',
    )


def test_a_sidecar_gives_a_photo_with_nothing_embedded_its_values() -> None:
    cap = parse_capture({'SourceFile': 'x.jpg'}, SIDECAR)
    assert cap.exif_status == 'ok'
    assert cap.title == 'Side title'


def test_a_sidecar_with_only_text_leaves_a_malformed_embedded_date_malformed() -> None:
    bad = {'ExifIFD:DateTimeOriginal': 'garbage'}
    assert parse_capture(bad, {'XMP-dc:Title': 'T'}).exif_status == 'malformed'
    assert parse_capture(bad, {SIDE_DATE: '2024:06:01 09:30:00'}).exif_status == 'ok'


def test_a_sidecar_position_must_be_a_valid_fix() -> None:
    cap = parse_capture(CLEAN, {'XMP-exif:GPSLatitude': 0, 'XMP-exif:GPSLongitude': 0})
    assert cap.location == parse_capture(CLEAN).location
    far = parse_capture(CLEAN, {'XMP-exif:GPSLatitude': 95, 'XMP-exif:GPSLongitude': 0.5})
    assert far.location == parse_capture(CLEAN).location
    only = parse_capture({}, {'XMP-exif:GPSLatitude': 12.5, 'XMP-exif:GPSLongitude': 7.5})
    assert only.has_location
    assert only.location is not None
    assert (only.location.altitude_m, only.location.speed_mps) == (None, None)


def test_the_sidecar_tags_are_requested_by_the_reader() -> None:
    assert all(key in SIDECAR_TAGS for key in SIDECAR if key != 'Composite:GPSAltitude')
    assert 'Composite:GPSAltitude' in SIDECAR_TAGS
    assert FILE_ERROR_KEY in (*SIDECAR_TAGS, FILE_ERROR_KEY)


def test_a_serial_stored_as_garbage_is_not_served_but_a_readable_one_is() -> None:
    from src.domain.capture_metadata import serial_suffix

    assert serial_suffix('0123456789') == '6789'
    assert serial_suffix('AB-12') == 'B-12'
    assert serial_suffix('xx|.h?') is None
    assert serial_suffix('') is None
    assert serial_suffix(None) is None


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('equirectangular', 'equirectangular'),
        (' equirectangular ', 'equirectangular'),
        ('cylindrical', None),
        ('Equirectangular', None),
        ('', None),
        (360, None),
    ],
)
def test_only_the_equirectangular_projection_makes_a_360_photo(
    value: object, expected: str | None
) -> None:
    cap = parse_capture({'XMP-GPano:ProjectionType': value, 'IFD0:Make': 'Acme'})
    assert cap.projection == expected


def test_a_file_with_no_projection_tag_has_none() -> None:
    assert parse_capture({'IFD0:Make': 'Acme'}).projection is None


@pytest.mark.parametrize(
    ('tags', 'expected'),
    [
        ({'Apple:ContentIdentifier': 'AAAA-1111'}, 'AAAA-1111'),
        ({'Keys:ContentIdentifier': 'AAAA-1111'}, 'AAAA-1111'),
        ({'Apple:ContentIdentifier': ' A-1 ', 'Keys:ContentIdentifier': 'B-2'}, 'A-1'),
        ({'Apple:ContentIdentifier': '  ', 'Keys:ContentIdentifier': 'B-2'}, 'B-2'),
        ({'Apple:ContentIdentifier': '  '}, None),
        # the family 0 group name ExifTool lists the tag under is not the key a -G1 read prints
        ({'MakerNotes:ContentIdentifier': 'A-1'}, None),
        ({'QuickTime:ContentIdentifier': 'A-1'}, None),
    ],
)
def test_the_apple_content_identifier_of_a_still_or_a_clip_is_read(
    tags: dict[str, object], expected: str | None
) -> None:
    assert parse_capture({'IFD0:Make': 'Apple', **tags}).content_identifier == expected


def test_a_file_with_no_content_identifier_has_none() -> None:
    assert parse_capture({'IFD0:Make': 'Acme'}).content_identifier is None
