"""The key rule of derived files (``src/domain/derived_keys.py``) and its generated cases."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from src.domain import derived_keys as dk
from src.domain.storage_keys import crop_key, make_key, motion_clip_key, raw_preview_key, rust_key


CASES = json.loads(
    (Path(__file__).resolve().parents[1] / 'contracts/json/derived_key_cases.json').read_text()
)


def test_the_cases_are_at_least_two_hundred_and_answer_the_functions() -> None:
    total = sum(len(CASES[k]) for k in ('box_ids', 'variants', 'crop_names', 'renditions', 'keys'))
    assert total >= 200
    for case in CASES['box_ids']:
        assert dk.box_id(case['box']) == case['box_id']
    for case in CASES['variants']:
        assert dk.variant(case['pad'], case['min_side'], case['max_side']) == case['variant']
    for case in CASES['crop_names']:
        name = dk.crop_name(case['box'], case['pad'], case['min_side'], case['max_side'])
        assert name == case['name']
        assert dk.CROP_NAME.fullmatch(name)
    for case in CASES['keys']:
        assert rust_key(case['python_key']) == case['rust_key']
        if case['kind'] == dk.CROPS:
            assert (
                crop_key(case['project_key'], case['image_id'], case['name']) == case['python_key']
            )


def test_a_detected_crop_name_is_the_one_of_the_stored_bbox_norm() -> None:
    from src.services.detection.geometry import bbox_norm

    assert len(CASES['detected_crops']) >= 40
    for case in CASES['detected_crops']:
        x1, y1, x2, y2 = case['frame_box']
        norm = bbox_norm((x1, y1, x2, y2), *case['size'])
        assert norm == case['bbox_norm']
        assert dk.crop_name(norm, 0.0, 0, 0) == case['name']


def test_the_preview_cases_are_the_python_cut_geometry() -> None:
    from src.domain.preview_geometry import padded_pixel_box

    assert len(CASES['previews']) >= 80
    for case in CASES['previews']:
        width, height = case['size']
        context, _box = padded_pixel_box(case['box'], width, height, case['pad'])
        assert list(context) == case['context'], case


def test_the_box_id_is_the_sha256_of_the_four_decimal_text() -> None:
    text = '0.1000:0.2000:0.5000:0.6000'
    assert dk.box_id((0.1, 0.2, 0.5, 0.6)) == hashlib.sha256(text.encode()).hexdigest()[:16]
    # values that differ only past the fourth decimal name the same box
    assert dk.box_id((0.10001, 0.2, 0.5, 0.6)) == dk.box_id((0.1, 0.2, 0.5, 0.6))
    assert dk.box_id((0, 0, 1, 1)) == dk.box_id((0.0, 0.0, 1.0, 1.0))


def test_the_variant_is_zero_for_the_plain_crop_else_eight_hex_characters() -> None:
    assert dk.variant() == dk.variant(0, 0, 0) == '0'
    text = json.dumps({'max_side': 1024, 'min_side': 320, 'pad': 0.6}, sort_keys=True)
    assert dk.variant(0.6, 320, 1024) == hashlib.sha256(text.encode()).hexdigest()[:8]
    assert dk.variant(1, 0, 0) == dk.variant(1.0, 0, 0) != '0'
    assert dk.variant(0.0, 0, 1) != '0'


def test_a_cut_may_reach_8192_on_the_max_side_and_4096_on_the_min_side() -> None:
    assert (dk.MAX_CUT_MIN_SIDE, dk.MAX_CUT_MAX_SIDE) == (4096, 8192)
    assert dk.variant(0.5, 4096, 8192) != dk.variant(0.5, 4096, 4096)
    assert dk.variant(0.0, 0, 8192) != '0'


def test_the_rendition_table_is_the_contracts_three_names() -> None:
    assert [(r.name, r.long_side, r.quality) for r in dk.RENDITIONS] == [
        ('grid_360', 360, 80),
        ('mid_720', 720, 85),
        ('preview_1600', 1600, 85),
    ]
    assert dk.rendition_file_name('mid_720') == 'mid_720.jpg'
    with pytest.raises(ValueError, match='unknown rendition'):
        dk.rendition('thumb')


@pytest.mark.parametrize(
    'bad',
    [
        lambda: dk.box_id((0.0, 0.0, float('nan'), 1.0)),
        lambda: dk.box_id((0.0, 0.0, 1.0)),
        lambda: dk.variant(-0.1),
        lambda: dk.variant(2.1),
        lambda: dk.variant(0.5, -1),
        lambda: dk.variant(0.5, 0, 8193),
        lambda: dk.variant(0.5, 4097, 8192),
        lambda: dk.variant(True),
        lambda: dk.derived_dir(0),
        lambda: dk.check_image_id('ABCDEF0123456789ABCDEF0123456789'),
    ],
)
def test_values_outside_the_rule_are_refused(bad: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match=r'.'):
        bad()


def test_the_raw_preview_key_is_by_project_and_the_content_of_the_raw() -> None:
    sha = 'ab' + '0' * 62
    assert dk.raw_preview_path(sha) == f'raw_previews/ab/{sha}.jpg'
    assert raw_preview_key(12, sha) == f'store/projects/12/derived/raw_previews/ab/{sha}.jpg'
    for bad in ('', 'AB' + '0' * 62, 'ab' + '0' * 61, 'ab' + '0' * 63, '../' + '0' * 61):
        with pytest.raises(ValueError, match=r'SHA-256'):
            dk.raw_preview_path(bad)


def test_the_raw_preview_cases_are_the_python_rule() -> None:
    assert len(CASES['raw_previews']) >= 6
    for case in CASES['raw_previews']:
        assert raw_preview_key(case['project_key'], case['sha256']) == case['python_key']
        assert rust_key(case['python_key']) == case['rust_key']


def test_a_thumbnail_key_is_on_the_store_root() -> None:
    key = make_key('store', *dk.derived_dir(12).split('/'), dk.THUMBS, 'a' * 32, 'grid_360.jpg')
    assert key == f'store/projects/12/derived/thumbs/{"a" * 32}/grid_360.jpg'


SHA = bytes.fromhex('3f9a1c04d2b7e85a6c11b9d0f4a2e3c7a1b2c3d4e5f60718293a4b5c6d7e8f90')
IMOHASH = bytes.fromhex('a1b2c3d4e5f60718293a4b5c6d7e8f90')


def test_the_cache_key_is_twelve_hex_of_the_content_hash_else_of_the_file_fingerprint() -> None:
    # the phone feed's SQL twin is left(encode(coalesce(content_sha256, imohash), 'hex'), 12)
    assert dk.cache_key(SHA, IMOHASH) == '3f9a1c04d2b7'
    assert dk.cache_key(None, IMOHASH) == 'a1b2c3d4e5f6'


def test_the_hex_form_gives_the_same_key() -> None:
    assert dk.cache_key_of_hex(SHA.hex(), IMOHASH.hex()) == dk.cache_key(SHA, IMOHASH)
    assert dk.cache_key_of_hex(None, IMOHASH.hex()) == dk.cache_key(None, IMOHASH)


def test_the_derived_motion_clip_is_named_as_the_front_keeps_it() -> None:
    # engine/crates/op_api/src/photo_path/motion_photo.rs keeps it as projects/<key>/derived/thumbs/<image id>/motion.mp4
    assert (
        motion_clip_key(12, 'a' * 32) == f'store/projects/12/derived/thumbs/{"a" * 32}/motion.mp4'
    )
    with pytest.raises(ValueError, match='32 lowercase hex'):
        motion_clip_key(12, 'not-an-id')


def test_a_photo_keeps_its_table_quality_in_420_and_a_poster_is_q90_in_444() -> None:
    assert [(c.name, c.quality, c.chroma) for c in dk.JPEG_CLASSES] == [
        ('photo', None, '420'),
        ('poster', 90, '444'),
    ]
    assert CASES['jpeg_classes'] == [c._asdict() for c in dk.JPEG_CLASSES]
    assert [r.quality for r in dk.RENDITIONS] == [80, 85, 85]
    with pytest.raises(ValueError, match='unknown JPEG class'):
        dk.check_jpeg_class('video')
