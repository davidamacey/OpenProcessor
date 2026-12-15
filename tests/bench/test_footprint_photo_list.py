"""The footprint photo list: built sorted from COCO annotations, and the committed one matches its digest."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.bench.footprint import photo_list


if TYPE_CHECKING:
    from pathlib import Path


def _annotations(tmp_path: Path, names: list[str]) -> Path:
    f = tmp_path / 'a.json'
    f.write_text(json.dumps({'images': [{'file_name': n} for n in names]}))
    return f


def test_first_names_are_sorted_and_cut(tmp_path: Path) -> None:
    ann = _annotations(tmp_path, ['000000000030.jpg', '000000000009.jpg', '000000000025.jpg'])
    assert photo_list.first_names(ann, 2) == ['000000000009.jpg', '000000000025.jpg']
    with pytest.raises(ValueError, match='fewer than'):
        photo_list.first_names(ann, 4)


def test_write_then_verify_and_tampering_is_caught(tmp_path: Path) -> None:
    names = ['a.jpg', 'b.jpg', 'c.jpg']
    lst, sums = tmp_path / 'l.txt', tmp_path / 'l.sha256'
    photo_list.write(names, lst, sums)
    photo_list.verify(lst, sums, 3)
    lst.write_text('a.jpg\nb.jpg\nd.jpg\n')
    with pytest.raises(ValueError, match='does not match'):
        photo_list.verify(lst, sums, 3)


def test_verify_refuses_an_unsorted_or_short_list(tmp_path: Path) -> None:
    lst, sums = tmp_path / 'l.txt', tmp_path / 'l.sha256'
    photo_list.write(['b.jpg', 'a.jpg'], lst, sums)
    with pytest.raises(ValueError, match='sorted'):
        photo_list.verify(lst, sums, 2)


def test_the_committed_list_matches_its_digest() -> (
    None
):  # smoke: the committed list matches its digest
    photo_list.verify()
