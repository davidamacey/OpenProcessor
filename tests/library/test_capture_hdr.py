"""The server knows which photos are HDR: the kind read from the tags (offline), carried by the capture row
and served by the photo's info (database tier, pending the wave run).

The dumps in ``engine/crates/op_media/tests/fixtures/exiftool/hdr_dumps.json`` are what ExifTool printed for public
sample files (never the images); the Rust reader is held to the same file by ``engine/crates/op_media/tests/capture_hdr.rs``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.capture_hdr import APPLE_GAIN_MAP_TAG, HDR_TAGS, hdr_kind
from src.domain.capture_metadata import (
    EXIFTOOL_TAGS,
    PARSER_VERSION,
    CaptureMetadata,
    parse_capture,
)
from src.services.library.photo_detail import hdr_words
from src.services.source_backfill.capture import capture_row


if TYPE_CHECKING:
    from src.domain.phone_words import HdrKind

DUMPS = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / 'engine/crates/op_media/tests/fixtures/exiftool/hdr_dumps.json'
    ).read_text()
)['cases']
JPEG = {'File:MIMEType': 'image/jpeg'}
AVIF = {'File:MIMEType': 'image/avif'}


def _merged(case: dict[str, Any]) -> dict[str, Any]:
    """The tags the reader hands the parser: the first read, and Apple's gain map version from the read of the
    embedded images (keys ``Doc<n>:<tag>``) under the key the first read would have printed."""
    tags = dict(case['tags'])
    for key, value in case.get('embedded', {}).items():
        if key.rsplit(':', 1)[-1] == 'HDRGainMapVersion':
            tags[APPLE_GAIN_MAP_TAG] = value
    return tags


@pytest.mark.parametrize('case', DUMPS, ids=[c['name'] for c in DUMPS])
def test_each_recorded_dump_gives_its_kind(case: dict[str, Any]) -> None:
    assert hdr_kind(_merged(case)) == case['expected']
    assert parse_capture(_merged(case)).hdr_kind == case['expected']


def test_the_dumps_cover_every_kind_and_both_gain_map_routes() -> None:
    assert {c['expected'] for c in DUMPS} == {'none', 'gain_map', 'pq', 'hlg'}
    assert any('embedded' in c for c in DUMPS)


def test_a_plain_jpeg_is_none_not_unknown() -> None:
    cap = parse_capture(JPEG)
    assert (cap.exif_status, cap.hdr_kind) == ('absent', 'none')


@pytest.mark.parametrize(
    'tags', [{}, {'ExifTool:Error': 'File format error'}, {'IFD0:Make': 'Acme'}]
)
def test_a_missing_tag_table_is_null_never_a_guess(tags: dict[str, Any]) -> None:
    assert parse_capture(tags).hdr_kind is None


def test_a_gain_map_beats_a_pq_transfer() -> None:
    tags = {**AVIF, 'QuickTime:TransferCharacteristics': 16, 'XMP-hdrgm:Version': '1.0'}
    assert hdr_kind(tags) == 'gain_map'


@pytest.mark.parametrize(
    ('tags', 'kind'),
    [
        ({**AVIF, 'QuickTime:TransferCharacteristics': 16}, 'pq'),
        ({**AVIF, 'QuickTime:TransferCharacteristics': '18'}, 'hlg'),
        ({**AVIF, 'QuickTime:TransferCharacteristics': 18.0}, 'hlg'),
        ({**AVIF, 'QuickTime:TransferCharacteristics': 13}, 'none'),
        ({**AVIF, 'QuickTime:TransferCharacteristics': True}, 'none'),
        ({'File:MIMEType': 'image/heic', 'QuickTime:TransferCharacteristics': 16}, 'pq'),
        ({'File:MIMEType': 'image/jpeg', 'QuickTime:TransferCharacteristics': 16}, 'none'),
        ({'File:MIMEType': 'video/mp4', 'QuickTime:TransferCharacteristics': 16}, 'none'),
        (
            {**AVIF, 'QuickTime:AuxiliaryImageType': 'urn:com:apple:photo:2020:aux:hdrgainmap'},
            'gain_map',
        ),
        (
            {**AVIF, 'QuickTime:AuxiliaryImageType': 'urn:mpeg:mpegB:cicp:systems:auxiliary:alpha'},
            'none',
        ),
        ({**AVIF, 'QuickTime:CompatibleBrands': ['avif', 'tmap']}, 'gain_map'),
        ({**AVIF, 'QuickTime:CompatibleBrands': 'tmap'}, 'gain_map'),
        ({**AVIF, 'QuickTime:CompatibleBrands': ['avif', 'mif1']}, 'none'),
        ({**JPEG, APPLE_GAIN_MAP_TAG: 131072}, 'gain_map'),
        ({**JPEG, 'XMP-hdrgm:Version': None}, 'none'),
    ],
)
def test_the_rules_of_the_kinds(tags: dict[str, Any], kind: str) -> None:
    assert hdr_kind(tags) == kind


def test_the_edit_and_maker_note_tags_are_never_signals() -> None:
    tags = {
        **JPEG,
        'XMP-crs:HDREditMode': 1,
        'XMP-GCamera:HDRPMakerNote': '(Binary data 22651 bytes)',
        'Apple:HDRHeadroom': 1.5,
        'Apple:HDRGain': 0,
    }
    assert hdr_kind(tags) == 'none'


def test_the_hdr_tags_are_asked_for_apart_from_the_capture_tags() -> None:
    assert set(HDR_TAGS).isdisjoint(EXIFTOOL_TAGS)
    assert all(':' in key for key in HDR_TAGS)


def test_the_parser_version_stepped_so_every_stored_photo_is_read_once_more() -> None:
    assert PARSER_VERSION == 'capture@6'


def test_the_capture_row_carries_the_kind_and_a_null_for_an_unread_photo() -> None:
    for tags, expected in (({**AVIF, 'XMP-hdrgm:Version': '1.0'}, 'gain_map'), ({}, None)):
        row = capture_row(parse_capture(tags), 'store', photo_key=1, analyser_id=9)
        assert row['hdr_kind'] == expected


@pytest.mark.parametrize(
    ('kind', 'words'),
    [
        (None, None),
        ('none', 'Standard range'),
        ('gain_map', 'HDR (gain map)'),
        ('pq', 'HDR (PQ)'),
        ('hlg', 'HDR (HLG)'),
    ],
)
def test_the_info_serves_the_word_of_the_kind(kind: HdrKind | None, words: str | None) -> None:
    assert hdr_words(kind) == words


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_stored_kind_is_served_by_the_info_and_an_unread_photo_serves_none(pg: Any) -> None:
    """Pending the wave run: ``store_states`` writes ``hdr_kind`` through the capture row, a photo with no
    capture row serves null, and a re-read under the stepped parser version rewrites the kind."""
    import asyncio

    import psycopg
    from db._library_gf_seed import library_photos, library_project
    from db._storage_seed import analyser

    from src.db.repos.state import store_states
    from src.db.session import async_session_factory, project_tx
    from src.services.library.photo_detail import read_photo_detail

    project = library_project(pg, 'hdr-info')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        old = analyser(conn, kind='capture_parser', name='capture', version='5')
        new = analyser(conn, kind='capture_parser', name='capture', version='6')

    async def info(photo_key: int, row: dict[str, Any] | None) -> tuple[str | None, str | None]:
        async with async_session_factory()() as session, project_tx(session, project):
            if row is not None:
                await store_states(session, project, capture=[row])
            detail = await read_photo_detail(session, project, 'store', photo_key)
        assert detail is not None
        return detail.hdr_kind, detail.hdr_label

    async def scenario() -> list[tuple[str | None, str | None]]:
        read, unread = await library_photos(project, 2)
        gain_map = parse_capture({**AVIF, 'XMP-hdrgm:Version': '1.0'})
        before = capture_row(
            CaptureMetadata(exif_status='ok'), 'store', photo_key=read, analyser_id=old
        )
        after = capture_row(gain_map, 'store', photo_key=read, analyser_id=new)
        return [await info(read, before), await info(read, after), await info(unread, None)]

    assert asyncio.run(scenario()) == [
        (None, None),
        ('gain_map', 'HDR (gain map)'),
        (None, None),
    ]
