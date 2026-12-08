"""The video container time rules: an offset tag, then the file's GPS time, then the per-make table,
else floating local time (``src/domain/quicktime_time_rules.py``, ``capture@2``).

QuickTime integer dates "should be stored as UTC" but many cameras store local time
(https://exiftool.org/TagNames/QuickTime.html, the ``QuickTimeUTC`` note), so a bare container
date is read as the wall clock unless the maker is known to write UTC.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.codegen import capture_cases
from src.domain.capture_metadata import parse_capture
from src.domain.quicktime_time_rules import RULES, rule_for, rules_document


CREATE = 'QuickTime:CreateDate'
KEYS_DATE = 'Keys:CreationDate'
USER_DATE = 'UserData:DateTimeOriginal'


def test_an_explicit_offset_tag_beats_everything_else() -> None:
    cap = parse_capture(
        {
            KEYS_DATE: '2024:03:05 14:22:11+01:00',
            CREATE: '2024:03:05 13:22:11',
            'GPS:GPSDateStamp': '2024:03:05',
            'GPS:GPSTimeStamp': '08:22:11',
            'Keys:Make': 'Apple',
        }
    )
    assert (cap.time_source, cap.offset_source) == ('container', 'container_offset')
    assert (cap.taken_local, cap.taken_utc, cap.offset_minutes) == (
        '2024-03-05T14:22:11',
        '2024-03-05T13:22:11',
        60,
    )
    assert cap.time_precision == 'second'


def test_an_offset_in_the_user_data_date_counts_too_and_fractions_are_kept() -> None:
    cap = parse_capture({USER_DATE: '2024:03:05 14:22:11.25-05:30'})
    assert (cap.taken_local, cap.taken_utc, cap.offset_minutes) == (
        '2024-03-05T14:22:11.25',
        '2024-03-05T19:52:11.25',
        -330,
    )
    assert cap.time_precision == 'subsecond'


def test_the_gps_time_of_the_same_pass_beats_the_make_table() -> None:
    cap = parse_capture(
        {
            CREATE: '2024:03:05 14:22:11',
            'GPS:GPSDateStamp': '2024:03:05',
            'GPS:GPSTimeStamp': '13:22:11',
            'Keys:Make': 'Apple',
        }
    )
    assert (cap.time_source, cap.offset_source, cap.offset_minutes) == (
        'container',
        'gps_utc_delta',
        60,
    )
    assert (cap.taken_local, cap.taken_utc) == ('2024-03-05T14:22:11', '2024-03-05T13:22:11')


def test_a_composite_gps_time_gives_the_offset_too() -> None:
    cap = parse_capture(
        {KEYS_DATE: '2024:03:05 14:22:11', 'Composite:GPSDateTime': '2024:03:05 13:22:11Z'}
    )
    assert (cap.offset_source, cap.offset_minutes) == ('gps_utc_delta', 60)


def test_a_maker_that_writes_utc_gives_the_instant_and_no_wall_clock() -> None:
    cap = parse_capture({CREATE: '2024:03:05 13:22:11', 'Keys:Make': 'Apple'})
    assert (cap.time_source, cap.offset_source) == ('container', 'make_table')
    assert (cap.taken_utc, cap.taken_local, cap.offset_minutes) == (
        '2024-03-05T13:22:11',
        None,
        None,
    )


def test_an_unknown_maker_or_none_stays_floating_local_time() -> None:
    for tags in (
        {CREATE: '2024:03:05 13:22:11', 'Keys:Make': 'Unheard Of Cameras'},
        {CREATE: '2024:03:05 13:22:11'},
    ):
        cap = parse_capture(tags)
        assert (cap.time_source, cap.offset_source) == ('container', 'none')
        assert (cap.taken_local, cap.taken_utc, cap.offset_minutes) == (
            '2024-03-05T13:22:11',
            None,
            None,
        )


def test_the_table_applies_to_the_integer_date_only() -> None:
    cap = parse_capture({KEYS_DATE: '2024:03:05 14:22:11', 'Keys:Make': 'Apple'})
    assert (cap.taken_local, cap.taken_utc, cap.offset_source) == (
        '2024-03-05T14:22:11',
        None,
        'none',
    )


def test_an_unset_or_garbled_container_date_is_skipped_never_malformed() -> None:
    cap = parse_capture({CREATE: '0000:00:00 00:00:00', KEYS_DATE: 'soon', 'IFD0:Make': 'Acme'})
    assert cap.exif_status == 'ok'
    assert (cap.taken_local, cap.taken_utc, cap.time_source) == (None, None, 'none')
    next_date = parse_capture({CREATE: '0000:00:00 00:00:00', USER_DATE: '2024:03:05 14:22:11'})
    assert (next_date.taken_local, next_date.time_source) == ('2024-03-05T14:22:11', 'container')


@pytest.mark.parametrize('offset', ['Z', '+15:00', '-12:30', '+01:75', '+0100'])
def test_a_date_with_a_zone_that_is_not_an_offset_is_a_bare_wall_clock(offset: str) -> None:
    cap = parse_capture({KEYS_DATE: f'2024:03:05 14:22:11{offset}'})
    if offset in {'Z', '+0100'}:
        assert cap.taken_local is None  # not the container date shape at all
    else:
        assert (cap.offset_source, cap.taken_local) == ('none', '2024-03-05T14:22:11')


def test_a_photo_clock_wins_over_a_container_date() -> None:
    cap = parse_capture(
        {'ExifIFD:DateTimeOriginal': '2024:03:05 14:22:11', CREATE: '2020:01:01 00:00:00'}
    )
    assert cap.time_source == 'exif_original'


def test_the_container_date_wins_over_the_gps_clock_alone() -> None:
    cap = parse_capture(
        {
            CREATE: '2024:03:05 14:22:11',
            'GPS:GPSDateStamp': '2024:03:05',
            'GPS:GPSTimeStamp': '01:00:00',
        }
    )
    assert (cap.time_source, cap.taken_local) == ('container', '2024-03-05T14:22:11')


def test_the_video_make_and_model_are_read_from_the_keys_atoms() -> None:
    cap = parse_capture({'Keys:Make': ' Apple ', 'Keys:Model': 'iPhone 15'})
    assert (cap.camera_make, cap.camera_model) == ('Apple', 'iPhone 15')
    both = parse_capture({'IFD0:Make': 'Photo Maker', 'Keys:Make': 'Apple'})
    assert both.camera_make == 'Photo Maker'


def test_a_utc_instant_outside_the_calendar_is_dropped_not_an_error() -> None:
    cap = parse_capture(
        {'ExifIFD:DateTimeOriginal': '0001:01:01 00:30:00', 'ExifIFD:OffsetTimeOriginal': '+01:00'}
    )
    assert (cap.taken_local, cap.taken_utc) == ('0001-01-01T00:30:00', None)
    video = parse_capture({KEYS_DATE: '9999:12:31 23:30:00-01:00'})
    assert (video.taken_local, video.taken_utc) == ('9999-12-31T23:30:00', None)


# ---- the table itself


def test_every_row_has_a_fixture_that_the_reader_reads_as_the_row_says() -> None:
    assert len(RULES) >= 3
    assert len({r.make for r in RULES}) == len(RULES)
    for rule in RULES:
        cap = parse_capture(capture_cases.rule_fixture(rule))
        assert cap.time_source == 'container', rule.make
        if rule.writes_utc:
            assert (cap.offset_source, cap.taken_local) == ('make_table', None), rule.make
            assert cap.taken_utc == '2024-03-05T13:22:11', rule.make
        else:
            assert (cap.offset_source, cap.taken_utc) == ('none', None), rule.make
            assert cap.taken_local == '2024-03-05T13:22:11', rule.make


def test_makes_are_matched_ignoring_case_and_padding() -> None:
    apple = rule_for('  APPLE ')
    assert apple is not None
    assert apple.make == 'apple'
    assert rule_for('Nobody') is None
    assert rule_for(None) is None


def test_the_generated_table_file_equals_the_python_source() -> None:
    committed = json.loads(
        (
            Path(__file__).resolve().parents[2] / 'contracts/json/quicktime_time_rules.json'
        ).read_text(encoding='utf-8')
    )
    assert committed == rules_document()
    assert capture_cases.render_rules() == (
        Path(__file__).resolve().parents[2] / 'contracts/json/quicktime_time_rules.json'
    ).read_text(encoding='utf-8')


def test_rule_fixtures_are_in_the_generated_cases() -> None:
    names = {name for name, _ in capture_cases.hand_cases()}
    assert {f'quicktime_rule_{r.make}' for r in RULES} <= names
