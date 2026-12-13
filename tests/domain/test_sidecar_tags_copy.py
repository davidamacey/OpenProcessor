"""The tags of an exported copy and of a sidecar, from one builder (plan 17 section 9)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from src.domain.sidecar_tags import (
    CopyPosition,
    ExportTemplate,
    copy_tags,
    people_may_be_written,
    rating_of,
    sidecar_tags,
    tag_target,
)


LOCAL = dt.datetime(2024, 5, 1, 10, 0, 0, tzinfo=dt.UTC).replace(
    tzinfo=None
)  # the served local time is naive
UTC = dt.datetime(2024, 5, 1, 8, 0, 0, tzinfo=dt.UTC).replace(
    tzinfo=None
)  # as photo_state serves it
FACTS: dict[str, Any] = {
    'taken_local': LOCAL,
    'taken_utc': UTC,
    'lat': 48.123_456,
    'lon': -122.987_654,
    'altitude_m': 30.0,
    'title': ' Sunset ',
    'caption': 'Line one\nline two',
    'keyword_paths': ['Travel/Portugal', 'Travel/Spain', 'Pets'],
}


@pytest.mark.parametrize(
    ('faces_on', 'action', 'choice', 'allowed'),
    [
        (True, 'show', 'keep', True),
        (True, 'show', 'coarse', True),
        (True, 'show', 'drop', True),
        (True, 'show', 'strip', False),
        (False, 'show', 'keep', False),
        (True, 'blur', 'keep', False),
        (True, 'hide', 'keep', False),
    ],
)
def test_people_are_named_only_with_faces_on_the_exports_action_show_and_no_strip(
    faces_on: bool, action: str, choice: str, allowed: bool
) -> None:
    assert people_may_be_written(faces_on=faces_on, faces_action=action, choice=choice) is allowed


def test_a_favourite_is_five_a_reject_minus_one_and_a_reject_wins() -> None:
    assert rating_of(favourite=True, pick='none') == 5
    assert rating_of(favourite=False, pick='reject') == -1
    assert rating_of(favourite=True, pick='reject') == -1
    assert rating_of(favourite=False, pick='pick') is None
    assert rating_of(favourite=False, pick='none') is None


def test_a_copy_names_the_keywords_and_the_caption_through_the_mwg_tags() -> None:
    built = copy_tags(choice='keep', **FACTS)
    assert built.tags['MWG:Keywords'] == ['Pets', 'Portugal', 'Spain']
    assert built.tags['XMP-lr:HierarchicalSubject'] == ['Pets', 'Travel|Portugal', 'Travel|Spain']
    assert built.tags['XMP-dc:Title'] == ['Sunset']
    assert built.tags['MWG:Description'] == ['Line one\nline two']
    assert 'XMP-dc:Subject' not in built.tags
    assert 'XMP-dc:Description' not in built.tags


def test_a_copy_gives_the_capture_time_as_the_exif_pair_and_the_xmp_date() -> None:
    tags = copy_tags(choice='keep', **FACTS).tags
    assert tags['ExifIFD:DateTimeOriginal'] == ['2024:05:01 10:00:00']
    assert tags['ExifIFD:OffsetTimeOriginal'] == ['+02:00']
    assert tags['XMP-photoshop:DateCreated'] == ['2024:05:01 10:00:00+02:00']
    unknown = copy_tags(choice='keep', **{**FACTS, 'taken_utc': None}).tags
    assert 'ExifIFD:OffsetTimeOriginal' not in unknown
    assert unknown['XMP-photoshop:DateCreated'] == ['2024:05:01 10:00:00']


def test_the_position_of_a_copy_follows_the_location_choice() -> None:
    assert copy_tags(choice='keep', **FACTS).position == CopyPosition(48.123456, -122.987654, 30.0)
    assert copy_tags(choice='coarse', **FACTS).position == CopyPosition(48.12, -122.99, None)
    assert copy_tags(choice='drop', **FACTS).position is None
    assert copy_tags(choice='keep', **{**FACTS, 'lat': None}).position is None


def test_a_copy_never_carries_a_place_as_a_tag() -> None:
    for choice in ('keep', 'coarse', 'drop'):
        tags = copy_tags(choice=choice, **FACTS).tags
        assert not any('GPS' in t or 'Location' in t or 'City' in t for t in tags), tags


def test_a_strip_copy_has_nothing_whatever_else_is_given() -> None:
    built = copy_tags(
        choice='strip',
        rating=5,
        people=['Ann'],
        region_info={'RegionList': []},
        template=ExportTemplate(creator='Bob'),
        **FACTS,
    )
    assert built.tags == {}
    assert built.position is None


def test_the_rating_the_people_and_the_template_are_written_as_given() -> None:
    tags = copy_tags(
        choice='keep',
        rating=-1,
        people=['Bob', 'Ann Smith', 'Bob', ' '],
        template=ExportTemplate(
            creator='Bob Smith', rights=' (c) 2024 ', credit=None, usage_terms=''
        ),
        **FACTS,
    ).tags
    assert tags['XMP-xmp:Rating'] == ['-1']
    assert tags['XMP-iptcExt:PersonInImage'] == ['Ann Smith', 'Bob']
    assert tags['XMP-dc:Creator'] == ['Bob Smith']
    assert tags['XMP-dc:Rights'] == ['(c) 2024']
    assert 'XMP-photoshop:Credit' not in tags
    assert 'XMP-xmpRights:UsageTerms' not in tags


def test_a_region_list_is_one_structure_value() -> None:
    region = {
        'AppliedToDimensions': {'W': 80, 'H': 60, 'Unit': 'pixel'},
        'RegionList': [{'Name': 'Ann, B', 'Type': 'Face'}],
    }
    tags = copy_tags(choice='keep', region_info=region, **FACTS).tags
    assert tags['XMP-mwg-rs:RegionInfo'] == [
        '{AppliedToDimensions={W=80,H=60,Unit=pixel},RegionList=[{Name=Ann|, B,Type=Face}]}'
    ]


def test_the_sidecar_follows_the_same_rules_in_the_xmp_names() -> None:
    tags = sidecar_tags(
        location_policy='store',
        origin='lib',
        rating=5,
        people=['Ann'],
        template=ExportTemplate(rights='(c) Bob'),
        **FACTS,
    )
    assert tags['XMP-xmp:Rating'] == ['5']
    assert tags['XMP-iptcExt:PersonInImage'] == ['Ann']
    assert tags['XMP-dc:Rights'] == ['(c) Bob']
    assert tags['XMP-dc:Subject'] == ['Pets', 'Portugal', 'Spain']
    assert tags['XMP-exif:DateTimeOriginal'] == ['2024:05:01 10:00:00+02:00']
    assert tags['XMP-exif:GPSLatitude'] == ['48.12345600']
    dropped = sidecar_tags(location_policy='drop', origin='lib', **FACTS)
    assert not any('GPS' in t for t in dropped)


@pytest.mark.parametrize(
    ('suffix', 'where'),
    [
        ('.jpg', 'inside'),
        ('.jpeg', 'inside'),
        ('.heic', 'inside'),
        ('.tif', 'inside'),
        ('.png', 'inside'),
        ('.webp', 'inside'),
        ('.dng', 'inside'),
        ('.cr2', 'sidecar'),
        ('.nef', 'sidecar'),
        ('.arw', 'sidecar'),
        ('.gif', 'none'),
        ('.bmp', 'none'),
        ('', 'none'),
    ],
)
def test_the_tags_of_a_file_go_inside_beside_or_nowhere_by_its_suffix(
    suffix: str, where: str
) -> None:
    assert tag_target(suffix) == where
