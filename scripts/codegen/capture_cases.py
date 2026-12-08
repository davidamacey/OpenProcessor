#!/usr/bin/env python3
"""Cases for the Rust capture mapping (plan 18a, slice R1x, module ``capture``).

Writes ``contracts/json/capture_cases.json``: tag sets (the dictionary one ExifTool read returns,
``-j -G1 -n``) and what ``src.domain.capture_metadata.parse_capture`` and
``src.domain.location_policy.apply_location_policy`` answered. The expectations are never typed
here: the Python functions are the definition and ``engine/crates/op_media`` is held to them case by case.

The tag sets come from two places:

* ``capture_raw_file_tags.py``: the tags ExifTool read from public camera files (RAW, a JPEG with
  a RAW name, a clock never set, a void or zero position);
* ``HAND_CASES`` below: missing tags, clocks with and without an offset or sub-seconds, GPS
  references and range limits, orientation 1 to 8 and values around them, focal lengths, texts with
  control characters, very long strings and numbers where text is expected;
* ``engine/crates/op_media/tests/fixtures/exiftool/recorded.json``: outputs of the real ExifTool over the
  committed test images and over copies of one of them that ExifTool itself tagged with made-up
  values (nothing private). ``--record`` writes that file (it needs ``exiftool`` on the PATH); the
  normal run and ``--check`` only read it, so they need no ExifTool.

Two Python behaviours the cases leave out because Python raises: a capture time within a day of
year 1 or 9999 whose UTC time falls outside the years 1 to 9999 (``OverflowError``), and a string
with a lone surrogate (not valid JSON text for the Rust reader).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


# a sibling module, imported the same way when this file runs as a script or is imported by the tests
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_raw_file_tags import RAW_FILE_TAGS


ROOT = Path(__file__).resolve().parents[2]
ERROR_KEY = 'ExifTool:Error'


def _domain() -> tuple[Any, Any]:
    """The two Python modules under test, imported once the repository root is importable."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.domain import capture_metadata, location_policy

    return capture_metadata, location_policy


OUT = ROOT / 'contracts' / 'json' / 'capture_cases.json'
RULES_OUT = ROOT / 'contracts' / 'json' / 'quicktime_time_rules.json'
RECORDED = (
    ROOT / 'engine' / 'crates' / 'op_media' / 'tests' / 'fixtures' / 'exiftool' / 'recorded.json'
)

OT = 'ExifIFD:DateTimeOriginal'
OFF = 'ExifIFD:OffsetTimeOriginal'
SUB = 'ExifIFD:SubSecTimeOriginal'
CD = 'ExifIFD:CreateDate'
GPSD = 'GPS:GPSDateStamp'
GPST = 'GPS:GPSTimeStamp'
LAT = 'Composite:GPSLatitude'
LON = 'Composite:GPSLongitude'
ALT = 'Composite:GPSAltitude'
STATUS = 'GPS:GPSStatus'
ACC = 'GPS:GPSHPositioningError'
DIR = 'GPS:GPSImgDirection'
MAKE = 'IFD0:Make'
MODEL = 'IFD0:Model'
LENS = 'ExifIFD:LensModel'
FL = 'ExifIFD:FocalLength'
FL35 = 'ExifIFD:FocalLengthIn35mmFormat'
ORI = 'IFD0:Orientation'

BASE_TIME = {OT: '2024:03:05 14:22:11'}
FIX = {LAT: 47.5, LON: 8.25}
ARABIC_2024 = '\u0662\u0660\u0662\u0664'  # 2024 in Arabic-Indic digits
LONG = 'a' * 200


def _time_cases() -> list[tuple[str, dict[str, Any]]]:
    cases: list[tuple[str, dict[str, Any]]] = [
        (
            'time_original_with_offset_and_subsec',
            {OT: '2024:03:05 14:22:11', OFF: '+01:00', SUB: '50'},
        ),
        ('time_original_no_offset', BASE_TIME),
        ('time_original_t_separator', {OT: '2024:03:05T14:22:11'}),
        ('time_original_padded_with_spaces', {OT: '  2024:03:05 14:22:11  ', OFF: ' -05:30 '}),
        (
            'time_createdate_only',
            {CD: '2023:12:31 23:59:59', 'ExifIFD:OffsetTimeDigitized': '+14:00'},
        ),
        (
            'time_createdate_digitized_subsec',
            {CD: '2023:12:31 23:59:59', 'ExifIFD:SubSecTimeDigitized': '123'},
        ),
        (
            'time_original_wins_over_createdate',
            {OT: '2024:03:05 14:22:11', CD: '2020:01:01 00:00:00'},
        ),
        ('time_malformed_original_stops_at_createdate', {OT: 'garbage', CD: '2020:01:01 00:00:00'}),
        ('time_original_null', {OT: None, CD: '2020:01:01 00:00:00'}),
        ('time_original_number', {OT: 20240305}),
        ('time_dashes', {OT: '2024-03-05 14:22:11'}),
        ('time_missing_seconds', {OT: '2024:03:05 14:22'}),
        ('time_trailing_text', {OT: '2024:03:05 14:22:11 DST'}),
        ('time_month_13', {OT: '2024:13:05 14:22:11'}),
        ('time_feb_30', {OT: '2024:02:30 14:22:11'}),
        ('time_feb_29_leap', {OT: '2024:02:29 14:22:11'}),
        ('time_feb_29_not_leap', {OT: '2023:02:29 14:22:11'}),
        ('time_feb_29_1900', {OT: '1900:02:29 14:22:11'}),
        ('time_feb_29_2000', {OT: '2000:02:29 14:22:11'}),
        ('time_hour_24', {OT: '2024:03:05 24:00:00'}),
        ('time_second_60', {OT: '2024:03:05 14:22:60'}),
        ('time_year_0000', {OT: '0000:01:01 00:00:00'}),
        ('time_year_0999_unpadded', {OT: '0999:06:15 10:00:00'}),
        ('time_year_0005_unpadded', {OT: '0005:06:15 10:00:00'}),
        ('time_year_9999', {OT: '9999:12:31 23:59:59'}),
        ('time_year_0001', {OT: '0001:01:01 00:00:00'}),
        ('time_year_1970_epoch', {OT: '1970:01:01 00:00:00', OFF: '+00:00'}),
        ('time_utc_crosses_midnight_back', {OT: '2024:03:01 00:30:00', OFF: '+02:00'}),
        ('time_utc_crosses_midnight_forward', {OT: '2024:02:28 23:30:00', OFF: '-02:00'}),
        ('time_utc_crosses_leap_day', {OT: '2024:02:29 23:30:00', OFF: '-03:00'}),
        ('time_utc_crosses_year', {OT: '2023:12:31 23:59:59', OFF: '-12:00'}),
        ('time_arabic_indic_digits', {OT: f'{ARABIC_2024}:03:05 14:22:11'}),
        ('time_fullwidth_digits', {OT: '\uff12\uff10\uff12\uff14:03:05 14:22:11'}),
        ('time_mixed_script_digits', {OT: '2024:03:05 14:22:11', SUB: '\u0661\u0662\u0663'}),
    ]
    for label, offset in [
        ('plus_14', '+14:00'), ('minus_12', '-12:00'), ('plus_14_01', '+14:01'),
        ('minus_12_01', '-12:01'), ('plus_05_45', '+05:45'), ('minutes_60', '+05:60'),
        ('hours_25', '+25:00'), ('no_colon', '+0100'), ('z', 'Z'), ('empty', ''),
        ('no_sign', '01:00'), ('plus_0', '+00:00'), ('minus_0', '-00:00'),
        ('number', 1), ('null', None), ('seconds', '+01:00:00'),
    ]:  # fmt: skip
        cases.append((f'offset_{label}', {**BASE_TIME, OFF: offset}))
    for label, subsec in [
        ('one_digit', '5'), ('zero', '0'), ('six', '123456'), ('seven', '1234567'),
        ('nine', '123456789'), ('ten', '1234567890'), ('empty', ''), ('letters', '12a'),
        ('padded', ' 42 '), ('int', 42), ('int_big', 1234567890), ('float', 4.5),
        ('negative_int', -5), ('bool', True), ('null', None), ('leading_zero_int_text', '007'),
    ]:  # fmt: skip
        cases.append((f'subsec_{label}', {**BASE_TIME, SUB: subsec}))
    return cases


def _gps_clock_cases() -> list[tuple[str, dict[str, Any]]]:
    local = {OT: '2024:03:05 14:22:11'}
    cases: list[tuple[str, dict[str, Any]]] = [
        ('gps_only_clock', {GPSD: '2024:03:05', GPST: '13:22:11'}),
        ('gps_only_clock_fraction', {GPSD: '2024:03:05', GPST: '13:22:11.987'}),
        ('gps_clock_fraction_empty', {GPSD: '2024:03:05', GPST: '13:22:11.'}),
        ('gps_clock_missing_date', {GPST: '13:22:11'}),
        ('gps_clock_missing_time', {GPSD: '2024:03:05'}),
        ('gps_clock_bad_date', {GPSD: '2024:13:05', GPST: '13:22:11'}),
        ('gps_clock_bad_time', {GPSD: '2024:03:05', GPST: '25:22:11'}),
        ('gps_clock_numbers', {GPSD: 20240305, GPST: 132211}),
        ('gps_clock_padded', {GPSD: ' 2024:03:05 ', GPST: ' 13:22:11 '}),
        ('gps_clock_hh_mm_only', {GPSD: '2024:03:05', GPST: '13:22'}),
        ('gps_delta_whole_hour', {**local, GPSD: '2024:03:05', GPST: '13:22:11'}),
        ('gps_delta_wins_over_nothing_but_not_over_offset_tag', {**local, OFF: '+02:00', GPSD: '2024:03:05', GPST: '13:22:11'}),
        ('gps_delta_invalid_offset_tag_falls_back', {**local, OFF: 'bad', GPSD: '2024:03:05', GPST: '13:22:11'}),
        ('gps_delta_createdate_clock', {CD: '2024:03:05 14:22:11', GPSD: '2024:03:05', GPST: '13:22:11'}),
        ('gps_delta_subsec_kept', {**local, SUB: '25', GPSD: '2024:03:05', GPST: '13:22:11'}),
        ('gps_delta_zero', {**local, GPSD: '2024:03:05', GPST: '14:22:11'}),
        ('gps_delta_negative_day_boundary', {OT: '2024:03:05 01:00:00', GPSD: '2024:03:05', GPST: '13:00:00'}),
        ('gps_delta_other_day_out_of_range', {OT: '2024:03:06 14:22:11', GPSD: '2024:03:05', GPST: '13:22:11'}),
    ]  # fmt: skip
    # Quarter-hour rounding at and around the ties (Python rounds half to even): the GPS clock
    # is ``seconds`` behind the camera clock.
    camera_s = 14 * 3600 + 22 * 60 + 11
    for seconds in [0, 1, 449, 450, 451, 899, 900, 1349, 1350, 1351, 2249, 2250, 2251, 3149, 3150, -449, -450, -451, -1350, -2250]:  # fmt: skip
        hours, rest = divmod(camera_s - seconds, 3600)
        minutes, secs = divmod(rest, 60)
        name = f'gps_delta_round_{seconds}s'.replace('-', 'minus_')
        cases.append(
            (name, {**local, GPSD: '2024:03:05', GPST: f'{hours:02d}:{minutes:02d}:{secs:02d}'})
        )
    for label, hh in [
        ('plus_14', '00:22:11'),
        ('plus_14_15', '00:07:11'),
        ('minus_12', '02:22:11'),
        ('minus_12_15', '02:37:11'),
    ]:
        cases.append((f'gps_delta_limit_{label}', {OT: '2024:03:05 14:22:11', GPSD: '2024:03:05', GPST: hh}))  # fmt: skip
    return cases


def _location_cases() -> list[tuple[str, dict[str, Any]]]:
    return [
        ('loc_plain', {**FIX}),
        ('loc_south_west_signed', {LAT: -33.8688, LON: -151.2093}),
        ('loc_all_fields', {**FIX, ALT: 410.5, ACC: 4.25, DIR: 90.5, STATUS: 'A'}),
        ('loc_negative_altitude', {**FIX, ALT: -12.5}),
        ('loc_altitude_text', {**FIX, ALT: '410.5'}),
        ('loc_altitude_junk', {**FIX, ALT: 'high'}),
        ('loc_lat_only', {LAT: 47.5}),
        ('loc_lon_only', {LON: 8.25}),
        ('loc_lat_90', {LAT: 90, LON: 0.5}),
        ('loc_lat_90_01', {LAT: 90.01, LON: 0.5}),
        ('loc_lat_minus_90', {LAT: -90, LON: -180}),
        ('loc_lon_180', {LAT: 1, LON: 180}),
        ('loc_lon_180_01', {LAT: 1, LON: 180.01}),
        ('loc_lon_minus_180_01', {LAT: 1, LON: -180.01}),
        ('loc_zero_zero', {LAT: 0, LON: 0}),
        ('loc_zero_zero_float', {LAT: 0.0, LON: -0.0}),
        ('loc_zero_lat_nonzero_lon', {LAT: 0, LON: 12.5}),
        ('loc_nonzero_lat_zero_lon', {LAT: 12.5, LON: 0}),
        ('loc_tiny', {LAT: 0.0000001, LON: 0.0000001}),
        ('loc_text_numbers', {LAT: '47.5', LON: ' 8.25 '}),
        ('loc_text_underscores', {LAT: '4_7.5', LON: '8.2_5'}),
        ('loc_text_bad_underscore', {LAT: '47_.5', LON: '8.25'}),
        ('loc_text_leading_underscore', {LAT: '_47.5', LON: '8.25'}),
        ('loc_text_exponent', {LAT: '4.75e1', LON: '8.25E0'}),
        ('loc_text_plus_sign', {LAT: '+47.5', LON: '+8.25'}),
        ('loc_text_dot_forms', {LAT: '.5', LON: '8.'}),
        ('loc_text_hex', {LAT: '0x10', LON: '8'}),
        ('loc_text_junk', {LAT: 'abc', LON: '8'}),
        ('loc_text_nan', {LAT: 'nan', LON: 8}),
        ('loc_text_inf', {LAT: 'inf', LON: 8}),
        ('loc_text_infinity', {LAT: 47, LON: '-Infinity'}),
        ('loc_text_arabic_digits', {LAT: '\u0664\u0667.\u0665', LON: '8.25'}),
        ('loc_text_empty', {LAT: '', LON: 8}),
        ('loc_bool', {LAT: True, LON: 8}),
        ('loc_null', {LAT: None, LON: None}),
        ('loc_list', {LAT: [47.5], LON: 8}),
        ('loc_dms_text', {LAT: '47 deg 30\' 0.00" N', LON: '8 deg 15\' 0.00" E'}),
        ('loc_status_void', {**FIX, STATUS: 'V'}),
        ('loc_status_void_lower', {**FIX, STATUS: 'v'}),
        ('loc_status_void_padded', {**FIX, STATUS: ' V '}),
        ('loc_status_void_separator', {**FIX, STATUS: 'V\x1c'}),
        ('loc_status_active', {**FIX, STATUS: 'A'}),
        ('loc_status_word', {**FIX, STATUS: 'Void'}),
        ('loc_status_number', {**FIX, STATUS: 5}),
        ('loc_accuracy_zero', {**FIX, ACC: 0}),
        ('loc_accuracy_negative', {**FIX, ACC: -1}),
        ('loc_accuracy_text', {**FIX, ACC: '12'}),
        ('loc_accuracy_junk', {**FIX, ACC: 'x'}),
        ('loc_heading_zero', {**FIX, DIR: 0}),
        ('loc_heading_359_99', {**FIX, DIR: 359.99}),
        ('loc_heading_360', {**FIX, DIR: 360}),
        ('loc_heading_negative', {**FIX, DIR: -0.5}),
        ('loc_with_clock', {**FIX, **BASE_TIME, OFF: '+01:00'}),
        ('loc_coarse_ties_a', {LAT: 0.125, LON: 0.135}),
        ('loc_coarse_ties_b', {LAT: 12.345, LON: -12.355}),
        ('loc_coarse_ties_c', {LAT: 2.675, LON: 1.005}),
        ('loc_coarse_to_zero', {LAT: 0.004, LON: -0.004}),
        ('loc_coarse_to_zero_edge', {LAT: 0.005, LON: 0.0049}),
        ('loc_coarse_negative_zero_lat', {LAT: -0.001, LON: 0.5}),
        ('loc_coarse_near_pole', {LAT: 89.996, LON: 179.996}),
        ('loc_coarse_long_fraction', {LAT: 47.123456789, LON: 8.987654321}),
    ]


def _orientation_cases() -> list[tuple[str, dict[str, Any]]]:
    values: list[tuple[str, Any]] = [
        *((f'n{n}', n) for n in range(11)), ('minus_1', -1), ('float_6', 6.0), ('float_6_5', 6.5),
        ('float_8_0000001', 8.0000001), ('float_0_9999999', 0.9999999), ('text_6', '6'),
        ('text_padded', ' 3 '), ('text_float', '3.0'), ('text_junk', 'Rotate 90 CW'), ('text_empty', ''),
        ('null', None), ('bool_true', True), ('huge', 10**30), ('nan_text', 'nan'), ('list', [6]),
    ]  # fmt: skip
    return [(f'orientation_value_{label}', {ORI: value}) for label, value in values]


def _camera_cases() -> list[tuple[str, dict[str, Any]]]:
    texts: list[tuple[str, Any]] = [
        ('plain', 'Canon'), ('padded', '  Canon EOS  '), ('empty', ''), ('spaces_only', '   '),
        ('control_chars', 'Ca\x00no\x07n\x1b'), ('tab_and_newline', 'Ca\tno\nn'), ('only_controls', '\x00\x01'),
        ('zero_width', 'Ca\u200bnon'), ('nbsp', 'Canon\u00a0EOS'), ('line_separator', 'A\u2028B'),
        ('bom', '\ufeffCanon'), ('private_use', 'A\ue000B'), ('combining', 'Cafe\u0301'), ('accents', 'Fujifilm X-T4 \u00e9'),
        ('emoji', 'Cam \U0001f4f7 era'), ('cjk', '\u30ab\u30e1\u30e9'), ('rtl', '\u0643\u0627\u0645\u064a\u0631\u0627'),
        ('len_127', 'a' * 127), ('len_128', 'a' * 128), ('len_129', 'a' * 129), ('len_200', LONG),
        ('truncation_leaves_trailing_space', 'a' * 127 + ' b'), ('truncation_inside_leading_space', ' ' + 'a' * 200),
        ('astral_at_limit', 'a' * 127 + '\U0001f4f7' + 'b'), ('int', 5), ('int_negative', -5), ('int_big', 123456789012345678),
        ('float', 1.5), ('float_whole', 5.0), ('float_1e16', 1e16), ('float_1e15', 1e15), ('float_123456789012345680', 1.2345678901234568e17),
        ('float_small', 1e-5), ('float_0_0001', 0.0001), ('float_negative_zero', -0.0), ('float_1e22', 1e22), ('float_1e300', 1e300),
        ('float_long', 0.1234567890123456), ('float_third', 1 / 3), ('float_2_5e_minus_7', 2.5e-7), ('bool_true', True),
        ('null', None), ('list', ['Canon']), ('object', {'a': 1}),
    ]  # fmt: skip
    cases: list[tuple[str, dict[str, Any]]] = []
    for label, value in texts:
        cases.append((f'make_{label}', {MAKE: value}))
        cases.append((f'model_{label}', {MODEL: value}))
        cases.append((f'lens_{label}', {LENS: value}))
    cases.append(
        (
            'camera_all_three',
            {
                MAKE: 'NIKON CORPORATION',
                MODEL: 'NIKON D850',
                LENS: 'AF-S NIKKOR 24-70mm f/2.8E ED VR',
            },
        )
    )
    return cases


def _focal_cases() -> list[tuple[str, dict[str, Any]]]:
    values: list[tuple[str, Any]] = [
        ('normal', 35), ('float', 4.5), ('zero', 0), ('zero_float', 0.0), ('negative', -1), ('tiny', 1e-9),
        ('absurd', 1e308), ('too_big_text', '1e999'), ('text', '5.6'), ('text_padded', ' 50 '),
        ('junk', 'wide'), ('with_unit', '35.0 mm'), ('nan', 'nan'), ('inf', 'inf'), ('bool', True), ('null', None),
    ]  # fmt: skip
    cases: list[tuple[str, dict[str, Any]]] = []
    for label, value in values:
        cases.append((f'focal_{label}', {FL: value}))
        cases.append((f'focal35_{label}', {FL35: value}))
    cases.append(('focal_both', {FL: 4.5, FL35: 24}))
    return cases


def _status_cases() -> list[tuple[str, dict[str, Any]]]:
    return [
        ('status_empty_tags', {}),
        ('status_unrelated_tags_only', {'EXIF:ModifyDate': '2024:03:05 14:22:11', 'File:FileSize': 5, 'SourceFile': 'x.jpg'}),
        ('status_modify_date_is_not_capture_time', {'EXIF:ModifyDate': '2024:03:05 14:22:11', MAKE: 'X'}),
        ('status_error_only', {ERROR_KEY: 'File format error'}),
        ('status_error_with_unrelated', {ERROR_KEY: 'Unknown file type', 'SourceFile': 'x.bin'}),
        ('status_error_with_tags', {ERROR_KEY: 'Truncated', MAKE: 'X', **BASE_TIME}),
        ('status_error_null_value', {ERROR_KEY: None}),
        ('status_one_tag_ok', {MAKE: 'X'}),
        ('status_null_tag_counts_as_present', {MAKE: None}),
        ('status_keys_without_group_are_ignored', {'DateTimeOriginal': '2024:03:05 14:22:11', 'Make': 'X'}),
        ('status_keys_other_group_are_ignored', {'XMP-exif:DateTimeOriginal': '2024:03:05 14:22:11', 'EXIF:Make': 'X'}),
        (
            'status_realistic_phone_photo',
            {
                'SourceFile': 'IMG_0001.jpg', OT: '2024:07:14 18:03:27', OFF: '+02:00', SUB: '412', CD: '2024:07:14 18:03:27',
                'ExifIFD:OffsetTimeDigitized': '+02:00', 'ExifIFD:SubSecTimeDigitized': '412', MAKE: 'Apple', MODEL: 'iPhone 15 Pro',
                LENS: 'iPhone 15 Pro back triple camera 6.765mm f/1.78', FL: 6.765, FL35: 24, ORI: 6, GPSD: '2024:07:14',
                GPST: '16:03:20', STATUS: 'A', ACC: 4.7, DIR: 211.4, LAT: 47.6205, LON: -122.3493, ALT: 56.1,
            },
        ),
    ]  # fmt: skip


def _gps_extra_cases() -> list[tuple[str, dict[str, Any]]]:
    spd, spd_ref, dir_ref, datum = (
        'GPS:GPSSpeed',
        'GPS:GPSSpeedRef',
        'GPS:GPSImgDirectionRef',
        'GPS:GPSMapDatum',
    )
    cases: list[tuple[str, dict[str, Any]]] = []
    for label, speed in [
        ('zero', 0), ('int', 36), ('float', 12.5), ('negative', -1), ('text', '36'), ('junk', 'fast'),
        ('null', None), ('bool', True), ('inf_text', 'inf'), ('big', 1e300),
    ]:  # fmt: skip
        cases.append((f'speed_kmh_{label}', {**FIX, spd: speed, spd_ref: 'K'}))
    for label, ref in [
        ('k', 'K'), ('lower_k', 'k'), ('mph', 'M'), ('knots', 'N'), ('padded', ' n '), ('unknown', 'X'),
        ('empty', ''), ('number', 5), ('null', None), ('long', 'KM'),
    ]:  # fmt: skip
        cases.append((f'speed_ref_{label}', {**FIX, spd: 10, spd_ref: ref}))
    cases.append(('speed_without_ref', {**FIX, spd: 10}))
    cases.append(('speed_without_fix', {spd: 10, spd_ref: 'K'}))
    for label, ref in [
        ('true', 'T'), ('magnetic', 'M'), ('lower', 'm'), ('padded', ' t '), ('other', 'X'),
        ('empty', ''), ('number', 3), ('null', None), ('word', 'True'),
    ]:  # fmt: skip
        cases.append((f'direction_ref_{label}', {**FIX, DIR: 45, dir_ref: ref}))
    for label, value in [
        ('wgs84', 'WGS-84'), ('padded', ' WGS-84 '), ('empty', ''), ('long', LONG), ('number', 84),
        ('null', None), ('control', 'WG\x00S'), ('list', ['WGS-84']),
    ]:  # fmt: skip
        cases.append((f'datum_{label}', {**FIX, datum: value}))
    cases.append(
        (
            'all_gps_extras',
            {**FIX, ALT: -3.5, spd: 36, spd_ref: 'K', DIR: 10, dir_ref: 'M', datum: 'WGS-84'},
        )
    )
    cases.extend(
        [
            ('gps_datetime_composite_only', {'Composite:GPSDateTime': '2024:03:05 13:22:11Z'}),
            ('gps_datetime_composite_fraction', {'Composite:GPSDateTime': '2024:03:05 13:22:11.5Z'}),
            ('gps_datetime_composite_no_z', {'Composite:GPSDateTime': '2024:03:05 13:22:11'}),
            ('gps_datetime_composite_dot_only', {'Composite:GPSDateTime': '2024:03:05 13:22:11.Z'}),
            ('gps_datetime_composite_bad', {'Composite:GPSDateTime': '2024:13:05 13:22:11Z'}),
            ('gps_datetime_composite_shape', {'Composite:GPSDateTime': '2024-03-05T13:22:11Z'}),
            ('gps_datetime_composite_with_clock', {OT: '2024:03:05 14:22:11', 'Composite:GPSDateTime': '2024:03:05 13:22:11Z'}),
            ('gps_stamps_win_over_composite', {OT: '2024:03:05 14:22:11', GPSD: '2024:03:05', GPST: '12:22:11', 'Composite:GPSDateTime': '2024:03:05 13:22:11Z'}),
            ('gps_stamps_bad_value_no_composite_fallback', {OT: '2024:03:05 14:22:11', GPSD: '2024:13:05', GPST: '12:22:11', 'Composite:GPSDateTime': '2024:03:05 13:22:11Z'}),
            ('gps_stamps_before_gps_existed', {GPSD: '0027:09:15', GPST: '07:35:24'}),
            ('gps_stamps_before_gps_existed_with_clock', {OT: '2020:05:01 10:00:00', GPSD: '0027:09:15', GPST: '07:35:24'}),
            ('gps_composite_before_gps_existed', {'Composite:GPSDateTime': '0027:09:15 07:35:24Z'}),
            ('gps_stamps_wrong_shape_composite_used', {OT: '2024:03:05 14:22:11', GPSD: '20240305', GPST: '12:22:11', 'Composite:GPSDateTime': '2024:03:05 13:22:11Z'}),
        ]
    )  # fmt: skip
    return cases


def _serial_cases() -> list[tuple[str, dict[str, Any]]]:
    capture_metadata, _ = _domain()
    cases: list[tuple[str, dict[str, Any]]] = [
        (f'serial_{tag.replace(":", "_")}', {tag: 'SN-0042'})
        for tag in capture_metadata.SERIAL_TAGS
    ]
    cases += [
        ('serial_exif_wins', {'ExifIFD:SerialNumber': 'E1', 'Canon:SerialNumber': 'C1', 'Nikon:SerialNumber': 'N1'}),
        ('serial_canon_before_nikon', {'Nikon:SerialNumber': 'N1', 'Canon:SerialNumber': 'C1'}),
        ('serial_internal_last', {'Panasonic:InternalSerialNumber': 'P1', 'Minolta:InternalSerialNumber': 'M1'}),
        ('serial_empty_falls_through', {'ExifIFD:SerialNumber': '', 'Sony:SerialNumber': 'S1'}),
        ('serial_spaces_fall_through', {'ExifIFD:SerialNumber': '   ', 'Sony:SerialNumber': 'S1'}),
        ('serial_number', {'ExifIFD:SerialNumber': 123456}),
        ('serial_float', {'ExifIFD:SerialNumber': 1.5}),
        ('serial_null_falls_through', {'ExifIFD:SerialNumber': None, 'Kodak:SerialNumber': 'K1'}),
        ('serial_long', {'ExifIFD:SerialNumber': LONG}),
        ('serial_control_characters', {'ExifIFD:SerialNumber': 'S\x00N\x07'}),
        ('serial_list', {'ExifIFD:SerialNumber': ['a']}),
        ('serial_lens_serial_is_not_requested', {'ExifIFD:LensSerialNumber': 'L1'}),
    ]  # fmt: skip
    return cases


def _text_cases() -> list[tuple[str, dict[str, Any]]]:
    caption = 'XMP-dc:Description'
    cases: list[tuple[str, dict[str, Any]]] = []
    for tag in ('IFD0:Software', 'Keys:Software'):
        cases += [(f'software_{tag}_{label}', {tag: v}) for label, v in [('plain', ' Editor 1.0 '), ('long', LONG), ('number', 12), ('empty', ''), ('null', None)]]  # fmt: skip
    cases += [
        ('software_ifd0_wins', {'IFD0:Software': 'A', 'Keys:Software': 'B'}),
        ('software_falls_through', {'IFD0:Software': '', 'Keys:Software': 'B'}),
        ('title_xmp_wins', {'XMP-dc:Title': 'X', 'IPTC:ObjectName': 'I', 'Keys:Title': 'K'}),
        ('title_iptc_second', {'XMP-dc:Title': ' ', 'IPTC:ObjectName': 'I', 'Keys:Title': 'K'}),
        ('title_keys_third', {'Keys:Title': 'K'}),
        ('title_256', {'XMP-dc:Title': 'T' * 256}),
        ('title_257', {'XMP-dc:Title': 'T' * 257}),
        ('title_control', {'XMP-dc:Title': 'A\tB\nC'}),
        ('title_number', {'XMP-dc:Title': 2024}),
        ('title_emoji_at_limit', {'XMP-dc:Title': 'a' * 255 + '\U0001f4f7b'}),
        ('caption_xmp_wins', {caption: 'X', 'IPTC:Caption-Abstract': 'I', 'IFD0:ImageDescription': 'D'}),
        ('caption_iptc_second', {caption: '', 'IPTC:Caption-Abstract': 'I', 'IFD0:ImageDescription': 'D'}),
        ('caption_description_third', {'IFD0:ImageDescription': 'D'}),
        ('caption_line_breaks_kept', {caption: 'One\nTwo\n\nThree'}),
        ('caption_crlf_to_lf', {caption: 'One\r\nTwo\rThree'}),
        ('caption_other_controls_dropped', {caption: 'A\x00B\x07C\tD\x1bE'}),
        ('caption_trimmed', {caption: '  \n lead and trail \n  '}),
        ('caption_only_breaks', {caption: '\n\n'}),
        ('caption_2000', {caption: 'c' * 2000}),
        ('caption_2001', {caption: 'c' * 2001}),
        ('caption_cut_leaves_trailing_break', {caption: 'c' * 1999 + '\n' + 'd' * 10}),
        ('caption_unicode_line_separator', {caption: 'A\u2028B'}),
        ('caption_number', {caption: 5}),
        ('caption_null', {caption: None}),
        ('caption_list', {caption: ['a']}),
    ]  # fmt: skip
    return cases


def _keyword_cases() -> list[tuple[str, dict[str, Any]]]:
    sub, kw, hier = 'XMP-dc:Subject', 'IPTC:Keywords', 'XMP-lr:HierarchicalSubject'
    return [
        ('keywords_flat_list', {sub: ['cat', 'dog']}),
        ('keywords_single_string', {sub: 'cat'}),
        ('keywords_iptc_single', {kw: 'bird'}),
        ('keywords_two_sources_in_order', {kw: ['bird'], sub: ['cat']}),
        ('keywords_hierarchy_leaf', {hier: 'Animals|Cat'}),
        ('keywords_hierarchy_list', {hier: ['Animals|Cat', 'Animals|Pets|Fish', 'plain']}),
        ('keywords_hierarchy_trailing_bar', {hier: 'Animals|'}),
        ('keywords_hierarchy_number', {hier: 5}),
        ('keywords_all_three', {sub: ['cat'], kw: ['Dog'], hier: ['Animals|Fish']}),
        ('keywords_repeat_ignoring_case', {sub: ['Cat', 'cat', 'CAT'], hier: 'x|cAt'}),
        ('keywords_repeat_non_ascii_case', {sub: ['\u00c9cole', '\u00e9cole', 'STRASSE', 'Stra\u00dfe']}),
        ('keywords_trimmed_and_empty_dropped', {sub: [' a ', '', '   ', None, 'b']}),
        ('keywords_numbers', {kw: [2024, 1.5, 'trip']}),
        ('keywords_bool_and_object_dropped', {sub: [True, {'a': 1}, [1], 'ok']}),
        ('keywords_long_word_cut', {sub: ['k' * 300]}),
        ('keywords_control_characters', {sub: ['a\x00b']}),
        ('keywords_200', {sub: [f'k{i}' for i in range(200)]}),
        ('keywords_201', {sub: [f'k{i}' for i in range(201)]}),
        ('keywords_500_over_three_sources', {sub: [f'a{i}' for i in range(150)], kw: [f'b{i}' for i in range(150)], hier: [f'x|c{i}' for i in range(150)]}),
        ('keywords_null', {sub: None}),
        ('keywords_empty_list', {sub: []}),
        ('rating_is_ignored', {'XMP-xmp:Rating': 5, 'IFD0:Rating': 4, 'IFD0:RatingPercent': 99}),
    ]  # fmt: skip


def rule_fixture(rule: Any) -> dict[str, Any]:
    """The tag set of a video of ``rule``'s maker: an integer date and the make atom."""
    return {'QuickTime:CreateDate': '2024:03:05 13:22:11', 'Keys:Make': rule.sample_make}


def _container_cases() -> list[tuple[str, dict[str, Any]]]:
    _domain()
    from src.domain import quicktime_time_rules

    kd, ud, cr = 'Keys:CreationDate', 'UserData:DateTimeOriginal', 'QuickTime:CreateDate'
    stamps = {GPSD: '2024:03:05', GPST: '13:22:11'}
    cases: list[tuple[str, dict[str, Any]]] = [
        (f'quicktime_rule_{rule.make}', rule_fixture(rule)) for rule in quicktime_time_rules.RULES
    ]
    cases += [
        ('container_keys_offset', {kd: '2024:03:05 14:22:11+01:00'}),
        ('container_keys_offset_negative_half_hour', {kd: '2024:03:05 14:22:11-05:30'}),
        ('container_keys_offset_fraction', {kd: '2024:03:05 14:22:11.25+01:00'}),
        ('container_keys_offset_nine_digit_fraction', {kd: '2024:03:05 14:22:11.123456789+01:00'}),
        ('container_keys_offset_t_separator', {kd: '2024:03:05T14:22:11+01:00'}),
        ('container_keys_offset_padded', {kd: '  2024:03:05 14:22:11+01:00  '}),
        ('container_user_offset', {ud: '2024:03:05 14:22:11+09:00'}),
        ('container_keys_offset_beats_user_offset', {kd: '2024:03:05 14:22:11+01:00', ud: '2024:03:05 14:22:11+09:00'}),
        ('container_user_offset_beats_bare_keys', {kd: '2024:03:05 14:22:11', ud: '2024:03:05 14:22:11+09:00'}),
        ('container_offset_beats_gps_and_table', {kd: '2024:03:05 14:22:11+01:00', cr: '2024:03:05 13:22:11', 'Keys:Make': 'Apple', **stamps}),
        ('container_offset_out_of_range_is_bare', {kd: '2024:03:05 14:22:11+15:00'}),
        ('container_offset_minutes_60_is_bare', {kd: '2024:03:05 14:22:11+01:75'}),
        ('container_zulu_is_not_a_container_date', {kd: '2024:03:05 14:22:11Z'}),
        ('container_offset_without_colon_is_not_a_container_date', {kd: '2024:03:05 14:22:11+0100'}),
        ('container_bare_keys', {kd: '2024:03:05 14:22:11'}),
        ('container_bare_user', {ud: '2024:03:05 14:22:11'}),
        ('container_bare_integer_date', {cr: '2024:03:05 13:22:11'}),
        ('container_bare_order_keys_first', {kd: '2024:03:05 14:22:11', ud: '2020:01:01 00:00:00', cr: '2019:01:01 00:00:00'}),
        ('container_unset_integer_date', {cr: '0000:00:00 00:00:00'}),
        ('container_unset_then_user', {cr: '0000:00:00 00:00:00', ud: '2024:03:05 14:22:11'}),
        ('container_garbled_keys_then_integer', {kd: 'soon', cr: '2024:03:05 13:22:11'}),
        ('container_number', {cr: 20240305}),
        ('container_null', {cr: None}),
        ('container_feb_30', {cr: '2024:02:30 13:22:11'}),
        ('container_gps_stamps_give_the_offset', {cr: '2024:03:05 14:22:11', **stamps}),
        ('container_gps_composite_gives_the_offset', {kd: '2024:03:05 14:22:11', 'Composite:GPSDateTime': '2024:03:05 13:22:11Z'}),
        ('container_gps_out_of_range', {cr: '2024:03:06 14:22:11', **stamps}),
        ('container_gps_beats_table', {cr: '2024:03:05 14:22:11', 'Keys:Make': 'Apple', **stamps}),
        ('container_table_utc_writer', {cr: '2024:03:05 13:22:11', 'Keys:Make': 'Apple'}),
        ('container_table_utc_writer_ifd0_make', {cr: '2024:03:05 13:22:11', 'IFD0:Make': ' SAMSUNG '}),
        ('container_table_local_writer', {cr: '2024:03:05 13:22:11', 'Keys:Make': 'GoPro'}),
        ('container_table_unknown_make', {cr: '2024:03:05 13:22:11', 'Keys:Make': 'Unheard Of Cameras'}),
        ('container_table_applies_to_the_integer_date_only', {kd: '2024:03:05 14:22:11', 'Keys:Make': 'Apple'}),
        ('container_table_make_with_fraction_in_keys_is_not_utc', {ud: '2024:03:05 14:22:11.5', 'Keys:Make': 'Apple'}),
        ('container_year_0001_offset_overflow', {kd: '0001:01:01 00:30:00+01:00'}),
        ('container_year_9999_offset_overflow', {kd: '9999:12:31 23:30:00-01:00'}),
        ('container_year_0999_unpadded', {kd: '0999:06:15 10:00:00+01:00'}),
        ('container_arabic_digits', {kd: f'{ARABIC_2024}:03:05 14:22:11+01:00'}),
        ('container_photo_clock_wins', {OT: '2024:03:05 14:22:11', cr: '2020:01:01 00:00:00'}),
        ('container_wins_over_gps_clock_alone', {cr: '2024:03:05 14:22:11', GPSD: '2024:03:04', GPST: '01:00:00'}),
        ('video_make_model_from_keys', {'Keys:Make': ' Apple ', 'Keys:Model': 'iPhone 15'}),
        ('video_make_ifd0_wins', {'IFD0:Make': 'Photo Maker', 'Keys:Make': 'Apple', 'IFD0:Model': 'P1', 'Keys:Model': 'K1'}),
        ('video_make_falls_through_when_ifd0_empty', {'IFD0:Make': '  ', 'Keys:Make': 'Apple'}),
        ('photo_utc_overflow_year_0001', {OT: '0001:01:01 00:30:00', OFF: '+01:00'}),
        ('photo_utc_overflow_year_9999', {OT: '9999:12:31 23:30:00', OFF: '-01:00'}),
    ]  # fmt: skip
    return cases


def _sidecar_cases() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """``(name, embedded tags, sidecar tags)``: the sidecar's own read merged into the file's."""
    sd, sc, sp = 'XMP-exif:DateTimeOriginal', 'XMP-xmp:CreateDate', 'XMP-photoshop:DateCreated'
    full: dict[str, Any] = {
        sd: '2024:06:01 09:30:00+02:00', 'XMP-tiff:Make': 'Side Maker', 'XMP-tiff:Model': 'Side Model',
        'XMP-aux:Lens': 'Side Lens', 'XMP-tiff:Orientation': 3, 'XMP-xmp:CreatorTool': 'Side Tool',
        'XMP-dc:Title': 'Side title', 'XMP-dc:Description': 'Side\ncaption', 'XMP-dc:Subject': ['sidekw'],
        'XMP-lr:HierarchicalSubject': ['A|B'], 'XMP-exif:GPSLatitude': 10.5, 'XMP-exif:GPSLongitude': -20.25,
        'Composite:GPSAltitude': -3.0,
    }  # fmt: skip
    embedded: dict[str, Any] = {
        OT: '2024:03:05 14:22:11', OFF: '+01:00', SUB: '50', MAKE: ' Acme ', MODEL: 'Cam1', LENS: 'Lens 1',
        FL: 35, FL35: 52, ORI: 6, LAT: 47.5, LON: 8.25, ALT: 410, ACC: 4, DIR: 90.5,
        'GPS:GPSSpeed': 36, 'GPS:GPSSpeedRef': 'K', 'GPS:GPSMapDatum': 'WGS-84', 'ExifIFD:SerialNumber': 'SN-1',
        'IFD0:Software': 'Cam fw', 'XMP-dc:Title': 'Embedded title', 'IPTC:Keywords': ['emb'],
    }  # fmt: skip
    keep = {'XMP-tiff:Make': 'Only Make'}
    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ('sidecar_full_over_embedded', embedded, full),
        ('sidecar_full_over_nothing', {}, full),
        ('sidecar_full_over_error_row', {ERROR_KEY: 'File format error'}, full),
        ('sidecar_make_only_keeps_the_rest', embedded, keep),
        ('sidecar_none_keys', embedded, {}),
        ('sidecar_unrequested_keys_only', embedded, {'XMP-x:XMPToolkit': 'x', 'XMP-xmp:Rating': 5}),
        ('sidecar_error_row', embedded, {ERROR_KEY: 'File format error'}),
        ('sidecar_empty_values_change_nothing', embedded, {'XMP-dc:Title': '', 'XMP-tiff:Make': '  ', 'XMP-dc:Subject': []}),
        ('sidecar_date_no_offset', embedded, {sc: '2024:06:01 09:30:00.5'}),
        ('sidecar_date_offset', embedded, {sd: '2024:06:01 09:30:00-05:30'}),
        ('sidecar_date_order_first_wins', {}, {sd: '2024:06:01 09:30:00', sc: '2020:01:01 00:00:00', sp: '2019:01:01 00:00:00'}),
        ('sidecar_date_garbled_skipped', {}, {sd: 'not a date', sc: '2024:06:01', sp: '2024:06:01 09:30:00-05:00'}),
        ('sidecar_date_zulu_is_not_a_date', embedded, {sd: '2024:06:01 09:30:00Z'}),
        ('sidecar_date_unset', embedded, {sd: '0000:00:00 00:00:00'}),
        ('sidecar_date_number', embedded, {sd: 20240601}),
        ('sidecar_date_offset_out_of_range', {}, {sd: '2024:06:01 09:30:00+15:00'}),
        ('sidecar_date_overflow_year_1', {}, {sd: '0001:01:01 00:30:00+01:00'}),
        ('sidecar_date_replaces_malformed_embedded', {OT: 'garbage'}, {sd: '2024:06:01 09:30:00'}),
        ('sidecar_text_keeps_malformed_embedded', {OT: 'garbage'}, {'XMP-dc:Title': 'T'}),
        ('sidecar_text_over_absent_embedded', {}, {'XMP-dc:Title': 'T'}),
        ('sidecar_text_over_unreadable_embedded', {ERROR_KEY: 'x'}, {'XMP-dc:Title': 'T'}),
        ('sidecar_gps_valid', embedded, {'XMP-exif:GPSLatitude': 12.5, 'XMP-exif:GPSLongitude': 7.5}),
        ('sidecar_gps_with_altitude', {}, {'XMP-exif:GPSLatitude': 12.5, 'XMP-exif:GPSLongitude': 7.5, 'Composite:GPSAltitude': -1}),
        ('sidecar_gps_zero_zero', embedded, {'XMP-exif:GPSLatitude': 0, 'XMP-exif:GPSLongitude': 0}),
        ('sidecar_gps_out_of_range', embedded, {'XMP-exif:GPSLatitude': 95, 'XMP-exif:GPSLongitude': 0.5}),
        ('sidecar_gps_lat_only', embedded, {'XMP-exif:GPSLatitude': 12.5}),
        ('sidecar_gps_text', {}, {'XMP-exif:GPSLatitude': '12.5', 'XMP-exif:GPSLongitude': ' 7.5 '}),
        ('sidecar_gps_replaces_void_embedded', {**embedded, 'GPS:GPSStatus': 'V'}, {'XMP-exif:GPSLatitude': 12.5, 'XMP-exif:GPSLongitude': 7.5}),
        ('sidecar_orientation_values', embedded, {'XMP-tiff:Orientation': 8}),
        ('sidecar_orientation_invalid_keeps_embedded', embedded, {'XMP-tiff:Orientation': 9}),
        ('sidecar_keywords_replace_embedded', embedded, {'XMP-dc:Subject': ['a', 'A', 'b']}),
        ('sidecar_hierarchy_only', embedded, {'XMP-lr:HierarchicalSubject': 'x|y|z'}),
        ('sidecar_caption_lines', embedded, {'XMP-dc:Description': 'a\r\nb\x00'}),
        ('sidecar_title_long', embedded, {'XMP-dc:Title': 'T' * 300}),
        ('sidecar_software_number', embedded, {'XMP-xmp:CreatorTool': 12}),
        ('sidecar_video_container_base', {'QuickTime:CreateDate': '2024:03:05 13:22:11', 'Keys:Make': 'Apple'}, {sd: '2024:06:01 09:30:00+02:00'}),
    ]  # fmt: skip
    regions = {MWG: {'RegionList': [_item('Eve', 'Face', 0.5)]}}
    cases += [
        (
            'sidecar_regions_over_embedded_regions',
            {REGION_FLAG: ['Face'], MWG: {'RegionList': [_item('Old', 'Face', 0.1)]}},
            regions,
        ),
        (
            'sidecar_regions_keep_embedded_when_sidecar_has_none',
            {REGION_FLAG: ['Face'], MWG: {'RegionList': [_item('Old', 'Face', 0.1)]}},
            {'XMP-dc:Title': 'T'},
        ),
        ('sidecar_regions_only_changes_nothing_else', embedded, regions),
    ]
    return [*cases, *_exported_sidecar_cases(embedded)]


def _exported_sidecar_cases(
    embedded: dict[str, Any],
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """An OpenProcessor sidecar (its ``CreatorTool``) is not merged: its values come back apart, in
    ``exported_edits``, and the file's own values stay."""
    maker = {'XMP-xmp:CreatorTool': 'OpenProcessor'}
    origin = {'XMP-xmp:Identifier': 'openprocessor:6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11'}
    ours: dict[str, Any] = {
        **maker, **origin, 'XMP-exif:DateTimeOriginal': '2020:01:02 03:04:05+02:00',
        'XMP-exif:GPSLatitude': 48.5, 'XMP-exif:GPSLongitude': -122.25, 'Composite:GPSAltitude': 12.5,
        'XMP-dc:Title': 'Sunset', 'XMP-dc:Description': 'Line one\nline two',
        'XMP-dc:Subject': ['Pier', 'Trip'], 'XMP-lr:HierarchicalSubject': ['Places|Coast|Pier'],
    }  # fmt: skip
    return [
        ('sidecar_exported_over_embedded', embedded, ours),
        ('sidecar_exported_over_nothing', {}, ours),
        ('sidecar_exported_marker_only_has_no_edits', embedded, {**maker, **origin}),
        ('sidecar_exported_without_origin', embedded, {**maker, 'XMP-dc:Subject': 'solo'}),
        ('sidecar_exported_foreign_origin_prefix', embedded, {**maker, 'XMP-xmp:Identifier': ['x', 'urn:y'], 'XMP-dc:Title': 'T'}),
        ('sidecar_exported_creator_is_case_sensitive', embedded, {'XMP-xmp:CreatorTool': 'openprocessor', 'XMP-dc:Title': 'T'}),
        ('sidecar_exported_keywords_dedupe_and_sort', {}, {**maker, 'XMP-dc:Subject': ['B', 'pier', 'a'], 'XMP-lr:HierarchicalSubject': ['Z|Pier', 'A|B|c', 'Z|Pier']}),
        ('sidecar_exported_regions_are_read_too', embedded, {**maker, **origin, MWG: {'RegionList': [_item('Eve', 'Face', 0.5)]}}),
        ('sidecar_exported_date_without_offset', embedded, {**maker, 'XMP-exif:DateTimeOriginal': '2020:01:02 03:04:05.5'}),
    ]  # fmt: skip


MWG = 'XMP-mwg-rs:RegionInfo'
MP = 'XMP-MP:RegionInfoMP'
REGION_FLAG = 'XMP-mwg-rs:RegionType'


def _area(x: float | str, w: float = 0.1, **extra: Any) -> dict[str, Any]:
    return {'X': x, 'Y': 0.3, 'W': w, 'H': 0.2, 'Unit': 'normalized', **extra}


def _item(name: str | None, kind: str, x: float | str, **area: Any) -> dict[str, Any]:
    item: dict[str, Any] = {'Area': _area(x, **area), 'Type': kind}
    if name is not None:
        item['Name'] = name
    return item


def _region_cases() -> list[tuple[str, dict[str, Any]]]:
    """Named face regions: the structured tags (``-struct``) the reader merges into the tag map."""
    dims = {'W': 4000, 'H': 3000, 'Unit': 'pixel'}
    flag = {REGION_FLAG: ['Face']}
    return [
        ('regions_mwg_unnamed_neighbour_keeps_pairing', {**flag, MWG: {'AppliedToDimensions': dims, 'RegionList': [
            _item('Alice', 'Face', 0.25), _item(None, 'Pet', 0.5), _item('Bob', 'Face', 0.75)]}}),
        ('regions_mwg_single_item_is_an_object', {**flag, MWG: {'RegionList': _item('Solo', 'Face', 0.4)}}),
        ('regions_mwg_without_dimensions', {**flag, MWG: {'RegionList': [_item('A', 'face', 0.4)]}}),
        ('regions_mwg_invalid_ones_dropped', {**flag, MWG: {'AppliedToDimensions': dims, 'RegionList': [
            _item('Bad unit', 'Face', 0.5, Unit='pixel'), _item('Outside', 'Face', 1.5), _item('Empty', 'Face', 0.5, w=0),
            _item('  ', 'Face', 0.5), _item('Dog', 'Pet', 0.5), _item('Text numbers', 'Face', '0.5'),
            {'Type': 'Face', 'Name': 'No area'}, 'not an item', _item('Long ' + 'n' * 200, 'Face', 0.6)]}}),
        ('regions_mwg_bad_dimensions_are_none', {**flag, MWG: {'AppliedToDimensions': {'W': 0, 'H': 3000},
            'RegionList': [_item('A', 'Face', 0.5)]}}),
        ('regions_mp_only', {'XMP-MP:RegionPersonDisplayName': ['Carol'], MP: {'Regions': [
            {'PersonDisplayName': 'Carol', 'Rectangle': '0.1, 0.2, 0.3, 0.4'}, {'Rectangle': '0.1, 0.2, 0.3, 0.4'},
            {'PersonDisplayName': 'Bad', 'Rectangle': '0.1, 0.2, 0.3'}]}}),
        ('regions_mwg_beats_mp', {**flag, MWG: {'RegionList': [_item('Dan', 'Face', 0.5)]},
            MP: {'Regions': [{'PersonDisplayName': 'Carol', 'Rectangle': '0.1, 0.2, 0.3, 0.4'}]}}),
        ('regions_flag_without_structure', dict(flag)),
        ('regions_too_many', {**flag, MWG: {'RegionList': [_item(f'P{i}', 'Face', 0.5) for i in range(250)]}}),
    ]  # fmt: skip


def _projection_cases() -> list[tuple[str, dict[str, Any]]]:
    """The GPano projection of a 360 photo: only ``equirectangular`` is a finding."""
    tag = 'XMP-GPano:ProjectionType'
    return [
        ('projection_equirectangular', {MAKE: 'Acme', tag: 'equirectangular'}),
        ('projection_padded', {MAKE: 'Acme', tag: ' equirectangular '}),
        ('projection_cylindrical', {MAKE: 'Acme', tag: 'cylindrical'}),
        ('projection_wrong_case', {MAKE: 'Acme', tag: 'Equirectangular'}),
        ('projection_number', {MAKE: 'Acme', tag: 360}),
        ('projection_alone', {tag: 'equirectangular'}),
    ]


def _content_identifier_cases() -> list[tuple[str, dict[str, Any]]]:
    """Apple's ContentIdentifier: the still's maker note (``Apple``) and the clip's ``Keys`` atom, trimmed;
    a blank one is none; the family 0 names ExifTool documents it under are not keys of a ``-G1`` read."""
    still, clip = 'Apple:ContentIdentifier', 'Keys:ContentIdentifier'
    return [
        ('content_identifier_still', {MAKE: 'Apple', still: 'BA805365-EABD-55AE-9F2B-0C7138119465'}),
        ('content_identifier_clip', {MAKE: 'Apple', clip: 'BA805365-EABD-55AE-9F2B-0C7138119465'}),
        ('content_identifier_padded', {MAKE: 'Apple', still: ' A-1 '}),
        ('content_identifier_still_beats_clip', {MAKE: 'Apple', still: 'A-1', clip: 'B-2'}),
        ('content_identifier_blank_falls_through', {MAKE: 'Apple', still: '  ', clip: 'B-2'}),
        ('content_identifier_blank', {MAKE: 'Apple', still: '  '}),
        ('content_identifier_number', {MAKE: 'Apple', still: 12345}),
        ('content_identifier_long', {MAKE: 'Apple', still: 'x' * 300}),
        ('content_identifier_family_zero_names', {MAKE: 'Apple', 'MakerNotes:ContentIdentifier': 'A-1', 'QuickTime:ContentIdentifier': 'B-2'}),
        ('content_identifier_alone', {still: 'A-1'}),
    ]  # fmt: skip


def _hdr_cases() -> list[tuple[str, dict[str, Any]]]:
    """The HDR kind: a gain map first, then PQ or HLG of a HEIF or AVIF still, else none; no tag table
    (no ``File:MIMEType``) is unknown. The signals of recorded public samples are in ``hdr_dumps.json``."""
    mime, tc = 'File:MIMEType', 'QuickTime:TransferCharacteristics'
    avif, heic, jpeg = {mime: 'image/avif'}, {mime: 'image/heic'}, {mime: 'image/jpeg'}
    return [
        ('hdr_plain_jpeg', dict(jpeg)),
        ('hdr_plain_jpeg_with_make', {MAKE: 'Acme', **jpeg}),
        ('hdr_no_tag_table', {MAKE: 'Acme'}),
        ('hdr_error_no_table', {ERROR_KEY: 'File format error'}),
        ('hdr_adobe_gain_map', {**jpeg, 'XMP-hdrgm:Version': '1.0'}),
        ('hdr_adobe_gain_map_number', {**jpeg, 'XMP-hdrgm:Version': 1.0}),
        ('hdr_apple_gain_map_merged', {**jpeg, 'XMP-HDRGainMap:HDRGainMapVersion': 131072}),
        ('hdr_aux_image_gain_map', {**heic, 'QuickTime:AuxiliaryImageType': 'urn:com:apple:photo:2020:aux:hdrgainmap'}),
        ('hdr_aux_image_alpha', {**avif, 'QuickTime:AuxiliaryImageType': 'urn:mpeg:mpegB:cicp:systems:auxiliary:alpha'}),
        ('hdr_tmap_brand_list', {**heic, 'QuickTime:CompatibleBrands': ['mif1', 'heic', 'tmap']}),
        ('hdr_tmap_brand_text', {**heic, 'QuickTime:CompatibleBrands': 'tmap'}),
        ('hdr_brands_without_tmap', {**heic, 'QuickTime:CompatibleBrands': ['mif1', 'heic']}),
        ('hdr_pq_avif', {**avif, tc: 16}),
        ('hdr_pq_heic', {**heic, tc: 16}),
        ('hdr_pq_text', {**avif, tc: '16'}),
        ('hdr_hlg_avif', {**avif, tc: 18}),
        ('hdr_hlg_float', {**avif, tc: 18.0}),
        ('hdr_sdr_transfer', {**avif, tc: 13}),
        ('hdr_transfer_bool', {**avif, tc: True}),
        ('hdr_pq_of_a_jpeg_is_none', {**jpeg, tc: 16}),
        ('hdr_pq_of_a_video_is_none', {mime: 'video/mp4', tc: 16}),
        ('hdr_gain_map_beats_pq', {**avif, tc: 16, 'XMP-hdrgm:Version': '1.0'}),
        ('hdr_null_gain_map_tag', {**jpeg, 'XMP-hdrgm:Version': None}),
        ('hdr_edit_and_maker_note_tags_are_no_signal', {**jpeg, 'XMP-crs:HDREditMode': 1, 'XMP-GCamera:HDRPMakerNote': 'x', 'Apple:HDRHeadroom': 1.5}),
        ('hdr_mime_not_text', {mime: 5}),
    ]  # fmt: skip


def hand_cases() -> list[tuple[str, dict[str, Any]]]:
    cases: list[tuple[str, dict[str, Any]]] = [
        *_status_cases(),
        *_time_cases(),
        *_gps_clock_cases(),
        *_location_cases(),
        *_orientation_cases(),
        *_camera_cases(),
        *_focal_cases(),
        *_gps_extra_cases(),
        *_serial_cases(),
        *_text_cases(),
        *_keyword_cases(),
        *_container_cases(),
        *_region_cases(),
        *_projection_cases(),
        *_content_identifier_cases(),
        *_hdr_cases(),
        *((f'rawfile_{name}', tags) for name, tags in RAW_FILE_TAGS.items()),
    ]
    names = [name for name, _ in cases]
    if len(names) != len(set(names)):
        raise ValueError('duplicate case name')
    return cases


# ---------------------------------------------------------------------------- recorded outputs

#: ``name -> exiftool write arguments`` for the copies of ``tests/fixtures/sample_image.jpg`` that
#: ExifTool tags. Every value is made up.
SCENARIOS: dict[str, list[str]] = {
    'tagged_full': [
        '-DateTimeOriginal=2024:03:05 14:22:11', '-OffsetTimeOriginal=+01:00', '-SubSecTimeOriginal=50',
        '-CreateDate=2024:03:05 14:22:12', '-OffsetTimeDigitized=+01:00', '-SubSecTimeDigitized=51',
        '-Make=TestCam', '-Model=T-1000', '-LensModel=Test Lens 35mm', '-FocalLength=35',
        '-FocalLengthIn35mmFormat=52', '-Orientation#=6',
    ],
    'tagged_gps_south_west': [
        '-DateTimeOriginal=2024:03:05 14:22:11', '-GPSLatitude=47.5', '-GPSLatitudeRef=S',
        '-GPSLongitude=8.25', '-GPSLongitudeRef=W', '-GPSAltitude=410', '-GPSAltitudeRef#=1',
        '-GPSStatus#=A', '-GPSImgDirection=90.5', '-GPSHPositioningError=4.25',
        '-GPSDateStamp=2024:03:05', '-GPSTimeStamp=13:22:11',
    ],
    'tagged_gps_north_east_void': [
        '-GPSLatitude=12.5', '-GPSLatitudeRef=N', '-GPSLongitude=100.25', '-GPSLongitudeRef=E', '-GPSStatus#=V',
    ],
    'tagged_gps_zero_zero': [
        '-GPSLatitude=0', '-GPSLatitudeRef=N', '-GPSLongitude=0', '-GPSLongitudeRef=E',
    ],
    'tagged_create_date_only': ['-CreateDate=2023:12:31 23:59:59'],
    'tagged_clock_with_gps_stamps_no_offset': [
        '-DateTimeOriginal=2024:03:05 14:22:11', '-GPSDateStamp=2024:03:05', '-GPSTimeStamp=13:22:11',
    ],
    'tagged_camera_only': ['-Make=Another Maker', '-Model=Z 9'],
    'tagged_orientation_3': ['-Orientation#=3'],
    'tagged_gps_extras': [
        '-GPSLatitude=47.5', '-GPSLatitudeRef=N', '-GPSLongitude=8.25', '-GPSLongitudeRef=E',
        '-GPSAltitude=12', '-GPSAltitudeRef#=0', '-GPSSpeed=36', '-GPSSpeedRef#=K',
        '-GPSImgDirection=90.5', '-GPSImgDirectionRef#=M', '-GPSMapDatum=WGS-84',
        '-GPSDateStamp=2024:03:05', '-GPSTimeStamp=13:22:11',
    ],
    'tagged_serial_and_software': ['-SerialNumber=SN-0042', '-Software=Test Editor 2.1'],
    'tagged_text': [
        '-XMP-dc:Title=A made-up title', '-XMP-dc:Description=First line', '-XMP-dc:Subject=cat',
        '-XMP-dc:Subject=dog', '-IPTC:Keywords=bird', '-XMP-lr:HierarchicalSubject=Animals|Cat',
        '-IPTC:ObjectName=Object name', '-IPTC:Caption-Abstract=Caption abstract',
        '-IFD0:ImageDescription=Image description', '-XMP-xmp:Rating=5',
    ],
}  # fmt: skip
SIDECAR_SKELETON = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about=""/></rdf:RDF></x:xmpmeta>\n'
)
#: The tags ExifTool writes into a copy of the skeleton above to make the recorded sidecar.
SIDECAR_WRITES = [
    '-XMP-exif:DateTimeOriginal=2024:06:01 09:30:00+02:00', '-XMP-tiff:Make=Side Maker',
    '-XMP-tiff:Model=Side Model', '-XMP-aux:Lens=Side Lens', '-XMP-tiff:Orientation#=3',
    '-XMP-xmp:CreatorTool=Side Tool', '-XMP-dc:Title=Side title', '-XMP-dc:Description=Side caption',
    '-XMP-dc:Subject=sidekw', '-XMP-lr:HierarchicalSubject=A|B', '-XMP-exif:GPSLatitude=47.5 N',
    '-XMP-exif:GPSLongitude=8.25 W', '-XMP-exif:GPSAltitude=12', '-XMP-exif:GPSAltitudeRef#=1',
    '-XMP-xmp:Rating=3',
]  # fmt: skip
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}
QUICKTIME_SUFFIXES = {'.mov', '.mp4', '.m4v', '.3gp'}

#: ``name -> ffmpeg metadata`` for the tiny generated videos (ffmpeg's lavfi colour source, 64x48,
#: one second; every value is made up). ``com.apple.quicktime.*`` keys become ``Keys:`` atoms.
VIDEOS: dict[str, list[str]] = {
    'video_phone_keys': [
        'creation_time=2024-03-05T13:22:11Z',
        'com.apple.quicktime.creationdate=2024-03-05T14:22:11+0100',
        'com.apple.quicktime.location.ISO6709=+47.5000+008.2500+410.000/',
        'com.apple.quicktime.make=Apple',
        'com.apple.quicktime.model=Test Phone',
    ],
    'video_integer_date_only': ['creation_time=2024-03-05T13:22:11Z'],
    'video_no_date': [],
}


def _tag_args(path: str = '', *, sidecar: bool = False) -> list[str]:
    """The arguments of the pool's request; a QuickTime container is read without ``-fast``."""
    capture_metadata, _ = _domain()
    from src.domain import capture_hdr

    own = (
        capture_metadata.SIDECAR_TAGS
        if sidecar
        else (*capture_metadata.EXIFTOOL_TAGS, *capture_hdr.HDR_TAGS)
    )
    wanted = (*own, ERROR_KEY)
    fast = [] if Path(path).suffix.lower() in QUICKTIME_SUFFIXES else ['-fast']
    return ['-j', '-G1', *fast, '-n', *(f'-{tag}' for tag in wanted)]


def _exiftool(*args: str, cwd: Path | None = None) -> str:
    program = shutil.which('exiftool')
    if program is None:
        raise SystemExit('--record needs exiftool on the PATH')
    done = subprocess.run(  # nosec B603  fixed argv, no shell; the program is looked up above
        [program, *args], cwd=cwd, capture_output=True, check=False, timeout=60
    )
    return done.stdout.decode()


def _read(path: str, cwd: Path, *, sidecar: bool = False) -> dict[str, Any]:
    out = _exiftool(*_tag_args(path, sidecar=sidecar), path, cwd=cwd)
    rows = json.loads(out) if out.strip() else [{}]
    return dict(rows[0])


def _record_videos(tmp: Path) -> list[dict[str, Any]]:
    """The recorded rows of the generated videos (needs ``ffmpeg`` as well as ``exiftool``)."""
    program = shutil.which('ffmpeg')
    if program is None:
        raise SystemExit('--record needs ffmpeg on the PATH for the video rows')
    rows = []
    for name, metadata in VIDEOS.items():
        flags = [arg for item in metadata for arg in ('-metadata', item)]
        path = tmp / f'{name}.mp4'
        subprocess.run(  # nosec B603  fixed argv, no shell; the program is looked up above
            [program, '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=blue:s=64x48:d=1:r=5',
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', 'use_metadata_tags', *flags, str(path)],
            check=True, timeout=60,
        )  # fmt: skip
        row = _read(path.name, tmp)
        row['SourceFile'] = f'scenario/{name}.mp4'
        rows.append({'name': f'scenario/{name}', 'row': row})
    return rows


def _record_sidecar(tmp: Path) -> dict[str, Any]:
    path = tmp / 'sidecar_full.xmp'
    path.write_text(SIDECAR_SKELETON, encoding='utf-8')
    _exiftool('-overwrite_original', '-q', *SIDECAR_WRITES, str(path))
    row = _read(path.name, tmp, sidecar=True)
    row['SourceFile'] = 'scenario/sidecar_full.xmp'
    return {'name': 'sidecar/sidecar_full', 'row': row}


def record() -> dict[str, Any]:
    """Run the real ExifTool over the committed images and the scenarios (needs ``exiftool``)."""
    version = _exiftool('-ver').strip()
    rows: list[dict[str, Any]] = []
    sources = sorted(
        p.relative_to(ROOT).as_posix()
        for base in ('engine/crates/frame_engine/tests/golden/host', 'tests/fixtures')
        for p in (ROOT / base).rglob('*')
        if p.suffix.lower() in IMAGE_SUFFIXES
    )
    for source in sources:
        row = _read(source, ROOT)
        row['SourceFile'] = source
        rows.append({'name': source, 'row': row})
    with tempfile.TemporaryDirectory(prefix='capture-record-') as tmp:
        for name, args in SCENARIOS.items():
            path = Path(tmp) / f'{name}.jpg'
            shutil.copyfile(ROOT / 'tests' / 'fixtures' / 'sample_image.jpg', path)
            _exiftool('-overwrite_original', '-q', *args, str(path))
            row = _read(path.name, Path(tmp))
            row['SourceFile'] = f'scenario/{name}.jpg'
            rows.append({'name': f'scenario/{name}', 'row': row})
        rows += _record_videos(Path(tmp))
        rows.append(_record_sidecar(Path(tmp)))
    return {'exiftool_version': version, 'args': _tag_args(), 'rows': rows}


def _recorded_cases() -> list[tuple[str, dict[str, Any]]]:
    data = json.loads(RECORDED.read_text(encoding='utf-8'))
    return [
        (f'recorded:{item["name"]}', item['row'])
        for item in data['rows']
        if not item['name'].startswith('sidecar/')
    ]


def _recorded_sidecar_cases() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """The recorded sidecar read merged into the recorded rows of the tagged photos."""
    rows = {
        item['name']: item['row']
        for item in json.loads(RECORDED.read_text(encoding='utf-8'))['rows']
    }
    sidecar = rows['sidecar/sidecar_full']
    return [
        (f'recorded:sidecar_over_{name}', rows[f'scenario/{name}'], sidecar)
        for name in ('tagged_full', 'tagged_gps_south_west', 'tagged_text', 'video_phone_keys')
    ]


# ------------------------------------------------------------------------------------ the file


def _encode(obj: Any) -> Any:
    return dataclasses.asdict(obj)


def build() -> dict[str, Any]:
    capture_metadata, location_policy = _domain()
    from src.domain import capture_hdr

    if capture_metadata.FILE_ERROR_KEY != ERROR_KEY:
        raise SystemExit('the file error key changed')
    parse_rows = []
    policy_rows = []
    for name, tags in [*hand_cases(), *_recorded_cases()]:
        meta = capture_metadata.parse_capture(tags)
        parse_rows.append({'name': name, 'tags': tags, 'expected': _encode(meta)})
        if meta.location is not None or name.startswith(
            ('loc_coarse', 'recorded:scenario/tagged_gps')
        ):
            policy_rows.append(
                {
                    'name': name,
                    'tags': tags,
                    'expected': {
                        policy: _encode(location_policy.apply_location_policy(meta, policy))
                        for policy in location_policy.LOCATION_POLICIES
                    },
                }
            )
    bad_policies = ['', 'STORE', 'store ', 'drop_all', 'none']
    for name, tags, sidecar in [*_sidecar_cases(), *_recorded_sidecar_cases()]:
        meta = capture_metadata.parse_capture(tags, sidecar)
        parse_rows.append(
            {'name': name, 'tags': tags, 'sidecar_tags': sidecar, 'expected': _encode(meta)}
        )
    for policy in bad_policies:
        try:
            location_policy.apply_location_policy(capture_metadata.parse_capture({**FIX}), policy)
        except ValueError:
            continue
        raise SystemExit(f'policy {policy!r} was accepted')
    return {
        'source': 'src/domain/capture_metadata.py parse_capture, src/domain/location_policy.py apply_location_policy',
        'parser_version': capture_metadata.PARSER_VERSION,
        'exiftool_tags': list(capture_metadata.EXIFTOOL_TAGS),
        'hdr_tags': list(capture_hdr.HDR_TAGS),
        'sidecar_tags': list(capture_metadata.SIDECAR_TAGS),
        'file_error_key': ERROR_KEY,
        'policies': list(location_policy.LOCATION_POLICIES),
        'refused_policies': bad_policies,
        'parse': parse_rows,
        'policy': policy_rows,
    }


def render() -> str:
    return json.dumps(build(), indent=1, ensure_ascii=True) + '\n'


def render_rules() -> str:
    """``contracts/json/quicktime_time_rules.json``: the per-make table the Rust reader embeds."""
    _domain()
    from src.domain import quicktime_time_rules

    return json.dumps(quicktime_time_rules.rules_document(), indent=1, ensure_ascii=True) + '\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare with the committed file')
    parser.add_argument('--record', action='store_true', help='re-record the ExifTool outputs')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.record:
        RECORDED.parent.mkdir(parents=True, exist_ok=True)
        RECORDED.write_text(
            json.dumps(record(), indent=1, ensure_ascii=True) + '\n', encoding='utf-8'
        )
        sys.stdout.write(f'wrote {RECORDED}\n')
    files = {args.out: render(), RULES_OUT: render_rules()}
    if args.check:
        stale = [
            path
            for path, text in files.items()
            if not path.is_file() or path.read_text(encoding='utf-8') != text
        ]
        for path in stale:
            sys.stderr.write(f'{path} is stale: run scripts/codegen/capture_cases.py\n')
        return 1 if stale else 0
    for path, text in files.items():
        path.write_text(text, encoding='utf-8')
        sys.stdout.write(f'wrote {path} ({len(text)} bytes)\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
