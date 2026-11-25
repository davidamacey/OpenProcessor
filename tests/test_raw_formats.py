"""The camera RAW names (``src/domain/raw_formats.py``) and their shared contract file."""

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
    (Path(__file__).resolve().parents[1] / 'contracts/json/raw_formats.json').read_text()
)


def test_the_contract_is_the_python_list() -> None:
    assert CONTRACT['raw_suffixes'] == list(RAW_SUFFIXES)
    assert CONTRACT['tiff_suffixes'] == list(TIFF_SUFFIXES)
    assert CONTRACT['raw_file_types'] == [s.removeprefix('.').upper() for s in RAW_SUFFIXES]


def test_every_suffix_is_lower_case_with_its_dot_and_listed_once() -> None:
    assert len(set(RAW_CANDIDATE_SUFFIXES)) == len(RAW_CANDIDATE_SUFFIXES)
    assert all(s.startswith('.') and s == s.lower() for s in RAW_CANDIDATE_SUFFIXES)


@pytest.mark.parametrize('file_type', CONTRACT['raw_file_types'])
def test_a_file_of_every_contract_type_is_a_candidate_in_either_case(file_type: str) -> None:
    assert is_raw_candidate(f'source/root/IMG_1.{file_type}')
    assert is_raw_candidate(f'source/root/IMG_1.{file_type.lower()}')


@pytest.mark.parametrize('name', ['a.jpg', 'a.png', 'a.heic', 'a.cr2.xmp', 'cr2', 'a.json'])
def test_other_files_are_not_candidates(name: str) -> None:
    assert not is_raw_candidate(f'source/root/{name}')
