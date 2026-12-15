"""The names a camera RAW can have: candidates for the front, which decides by content."""

from __future__ import annotations

import pytest

from src.domain.frame_engine_derived import CutSpec
from src.domain.photo_refresh import ASPECT_TOLERANCE
from src.domain.raw_formats import (
    CUT_TOO_LARGE,
    PREVIEW_ASPECT,
    PREVIEW_SMALL,
    RAW_CANDIDATE_SUFFIXES,
    RAW_PREVIEW_MIN_LONG_SIDE,
    RAW_SUFFIXES,
    TIFF_SUFFIXES,
    is_raw_candidate,
    preview_serves,
)


RAW_FILE_TYPES = [s.removeprefix('.').upper() for s in RAW_SUFFIXES]


@pytest.mark.parametrize('file_type', RAW_FILE_TYPES)
def test_a_file_of_every_raw_type_is_a_candidate_in_either_case(file_type: str) -> None:
    assert is_raw_candidate(f'source/root/IMG_1.{file_type}')
    assert is_raw_candidate(f'source/root/IMG_1.{file_type.lower()}')


def test_the_suffixes_are_lower_case_with_a_dot_and_tiff_is_a_candidate_not_a_raw_name() -> None:
    assert all(s.startswith('.') and s == s.lower() for s in RAW_CANDIDATE_SUFFIXES)
    assert {'.tif', '.tiff'} <= set(RAW_CANDIDATE_SUFFIXES)
    assert not {'.tif', '.tiff'} & set(RAW_SUFFIXES)
    assert set(RAW_CANDIDATE_SUFFIXES) == {*RAW_SUFFIXES, *TIFF_SUFFIXES}


def test_a_sinar_sti_is_listed_as_the_tiff_it_is() -> None:
    # ExifTool reads a Sinar back's .sti as File:FileType TIFF (a TIFF with the sensor image in a later
    # directory), so the name is a TIFF candidate, never a RAW name the front would refuse as no RAW
    assert '.sti' in TIFF_SUFFIXES
    assert '.sti' not in RAW_SUFFIXES
    assert is_raw_candidate('source/root/scan - f3 (4:3).STI')


@pytest.mark.parametrize(
    'suffix',
    [
        '.cr2',
        '.cr3',
        '.crw',
        '.nef',
        '.nrw',
        '.arw',
        '.srf',
        '.sr2',
        '.dng',
        '.raf',
        '.orf',
        '.rw2',
    ],
)
def test_the_main_makers_are_named(suffix: str) -> None:
    assert suffix in RAW_SUFFIXES


@pytest.mark.parametrize(
    ('key', 'expected'),
    [
        ('source/r/a/IMG_1.CR2', True),
        ('source/r/a/img_1.Dng', True),
        ('source/r/a/scan.TIF', True),
        ('source/r/a/IMG_1.jpg', False),
        ('source/r/a/IMG_1.heic', False),
        ('source/r/a/cr2', False),
        ('source/r/a.cr2/photo.jpg', False),
    ],
)
def test_a_key_is_a_candidate_by_its_last_suffix_in_either_case(key: str, expected: bool) -> None:
    assert is_raw_candidate(key) is expected


WHOLE = (0.0, 0.0, 1.0, 1.0)
FULL = (7752, 5178)


def test_the_bar_is_a_named_constant_of_3000_pixels() -> None:
    assert RAW_PREVIEW_MIN_LONG_SIDE == 3000


@pytest.mark.parametrize(
    ('long_side', 'reason'),
    [(2999, PREVIEW_SMALL), (3000, None), (3001, None)],
)
def test_a_preview_serves_from_3000_pixels_on_its_long_side(
    long_side: int, reason: str | None
) -> None:
    full = (6000, 4000)
    preview = (long_side, round(long_side * 4000 / 6000))
    assert preview_serves(preview, full, []) == reason


def test_a_portrait_preview_is_measured_on_its_long_side_too() -> None:
    assert preview_serves((2000, 3000), (4000, 6000), []) is None
    assert preview_serves((1999, 2999), (4000, 6000), []) == PREVIEW_SMALL


def test_a_preview_cropped_differently_is_refused_by_the_same_bar_a_refreshed_photo_keeps_its_boxes_by() -> (
    None
):
    full = (6000, 4000)
    inside = (3000, round(3000 / (6000 / 4000) * (1 + ASPECT_TOLERANCE * 0.9)))
    outside = (3000, round(3000 / (6000 / 4000) * (1 + 0.006)))
    assert preview_serves(inside, full, []) is None
    assert preview_serves(outside, full, []) == PREVIEW_ASPECT


def test_the_x_h2_preview_of_4416_pixels_serves_a_whole_frame_up_to_its_own_pixels() -> None:
    preview = (4416, 2944)
    for side in (1280, 2048, 4096, 4416):
        assert preview_serves(preview, FULL, [CutSpec(WHOLE, max_side=side)]) is None, side
    assert preview_serves(preview, FULL, [CutSpec(WHOLE, max_side=8192)]) == CUT_TOO_LARGE


def test_a_cut_at_source_size_needs_the_full_decode_whatever_the_box() -> None:
    preview = (4416, 2944)
    assert preview_serves(preview, FULL, [CutSpec(WHOLE)]) == CUT_TOO_LARGE
    assert preview_serves(preview, FULL, [CutSpec((0.1, 0.1, 0.2, 0.2))]) == CUT_TOO_LARGE


def test_a_box_serves_when_its_padded_pixels_in_the_preview_reach_the_cut_side() -> None:
    preview = (4416, 2944)
    box = (0.25, 0.25, 0.75, 0.75)  # half the frame: 2,208 px wide in the preview
    assert preview_serves(preview, FULL, [CutSpec(box, max_side=2208)]) is None
    assert preview_serves(preview, FULL, [CutSpec(box, max_side=2209)]) == CUT_TOO_LARGE
    # pad grows the box by its own size on every side: 0.5 + 2 * 0.25 = the whole width (clamped to the frame)
    assert preview_serves(preview, FULL, [CutSpec(box, pad=0.5, max_side=4416)]) is None
    assert preview_serves(preview, FULL, [CutSpec(box, pad=0.5, max_side=4417)]) == CUT_TOO_LARGE


def test_one_cut_too_large_among_cuts_that_fit_sends_the_raw() -> None:
    preview = (4416, 2944)
    cuts = [CutSpec(WHOLE, max_side=2048), CutSpec(WHOLE, max_side=8192)]
    assert preview_serves(preview, FULL, cuts) == CUT_TOO_LARGE
    assert preview_serves(preview, FULL, cuts[:1]) is None


def test_the_first_failing_rule_names_the_reason_small_before_aspect_before_cuts() -> None:
    assert preview_serves((2000, 1000), FULL, [CutSpec(WHOLE)]) == PREVIEW_SMALL
    assert preview_serves((4416, 3500), FULL, [CutSpec(WHOLE)]) == PREVIEW_ASPECT
