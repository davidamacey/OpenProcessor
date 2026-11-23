"""Apple edit recipes: the format, version and adjustment identifiers, and what is refused."""

from __future__ import annotations

import json
import plistlib
import zlib

import pytest

from src.services.library.metadata.aae import AAE_MAX_BYTES, AaeError, parse_aae


def _deflate(document: object) -> bytes:
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return compressor.compress(json.dumps(document).encode()) + compressor.flush()


def _aae(**fields: object) -> bytes:
    return plistlib.dumps(
        {
            'adjustmentFormatIdentifier': 'com.apple.photo',
            'adjustmentFormatVersion': '1.4',
            **fields,
        }
    )


def test_a_photo_edit_gives_its_format_version_and_adjustment_identifiers() -> None:
    data = _aae(
        adjustmentData=_deflate(
            {'adjustments': [{'identifier': 'Crop', 'settings': {}}, {'identifier': 'SmartTone'}]}
        )
    )

    assert parse_aae(data) == {
        'format': 'com.apple.photo',
        'version': '1.4',
        'adjustments': ['Crop', 'SmartTone'],
    }


def test_a_slow_motion_edit_is_recorded_with_no_adjustments() -> None:
    data = plistlib.dumps(
        {
            'adjustmentFormatIdentifier': 'com.apple.video.slomo',
            'adjustmentFormatVersion': '1.0',
            'adjustmentData': plistlib.dumps({'rate': 1}, fmt=plistlib.FMT_BINARY),
        }
    )
    assert parse_aae(data) == {
        'format': 'com.apple.video.slomo',
        'version': '1.0',
        'adjustments': [],
    }


def test_an_unknown_version_is_recorded_as_read() -> None:
    data = _aae(adjustmentFormatVersion='9.99', adjustmentData=_deflate({'adjustments': []}))
    assert parse_aae(data)['version'] == '9.99'


@pytest.mark.parametrize(
    ('data', 'why'),
    [
        (b'not a plist', 'not a property list'),
        (b'x' * (AAE_MAX_BYTES + 1), 'at most'),
        (b'<?xml version="1.0"?><!DOCTYPE p [<!ENTITY a "b">]><plist><dict/></plist>', 'entity'),
        (plistlib.dumps(['a list']), 'dictionary'),
        (_aae(adjustmentData=b'not deflate'), 'raw deflate'),
        (_aae(adjustmentData=zlib.compress(b'x')), 'raw deflate'),
        (_aae(), None),
    ],
)
def test_a_file_that_is_no_recipe_is_refused(data: bytes, why: str | None) -> None:
    if why is None:
        assert parse_aae(data)['adjustments'] == []
        return
    with pytest.raises(AaeError, match=why):
        parse_aae(data)


def test_adjustment_data_that_inflates_past_the_bound_is_refused() -> None:
    bomb = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    data = bomb.compress(b' ' * (9 * 1024 * 1024)) + bomb.flush()
    with pytest.raises(AaeError, match='more than'):
        parse_aae(_aae(adjustmentData=data))
