"""The names a camera RAW can have: candidates for the front, which decides by content."""

from __future__ import annotations

import pytest

from src.domain.raw_formats import RAW_CANDIDATE_SUFFIXES, RAW_SUFFIXES, is_raw_candidate


def test_the_suffixes_are_lower_case_with_a_dot_and_tiff_is_a_candidate_not_a_raw_name() -> None:
    assert all(s.startswith('.') and s == s.lower() for s in RAW_CANDIDATE_SUFFIXES)
    assert {'.tif', '.tiff'} <= set(RAW_CANDIDATE_SUFFIXES)
    assert not {'.tif', '.tiff'} & set(RAW_SUFFIXES)
    assert set(RAW_CANDIDATE_SUFFIXES) == {*RAW_SUFFIXES, '.tif', '.tiff'}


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
