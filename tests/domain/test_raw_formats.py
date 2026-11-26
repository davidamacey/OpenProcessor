"""The names a camera RAW can have: candidates for the front, which decides by content."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.domain.raw_formats import (
    RAW_CANDIDATE_SUFFIXES,
    RAW_SUFFIXES,
    TIFF_SUFFIXES,
    is_raw_candidate,
)


CONTRACT = json.loads(
    (Path(__file__).resolve().parents[2] / 'contracts/json/raw_formats.json').read_text()
)


def test_the_contract_the_front_is_held_to_is_the_python_list() -> None:
    assert CONTRACT['raw_suffixes'] == list(RAW_SUFFIXES)
    assert CONTRACT['tiff_suffixes'] == list(TIFF_SUFFIXES)
    assert CONTRACT['raw_file_types'] == [s.removeprefix('.').upper() for s in RAW_SUFFIXES]


@pytest.mark.parametrize('file_type', CONTRACT['raw_file_types'])
def test_a_file_of_every_contract_type_is_a_candidate_in_either_case(file_type: str) -> None:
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
