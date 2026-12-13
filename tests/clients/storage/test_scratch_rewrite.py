"""``rewrite_each`` replaces a scratch file by a new one; a hard link made before keeps the old bytes."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from src.clients.storage.scratch import rewrite_each


if TYPE_CHECKING:
    from pathlib import Path


def test_a_file_becomes_what_its_function_makes_and_a_link_to_it_keeps_the_old_bytes(
    tmp_path: Path,
) -> None:
    kept = tmp_path / 'kept.bin'
    kept.write_bytes(b'abc')
    linked = tmp_path / 'linked.bin'
    os.link(kept, linked)

    rewrite_each([(linked, lambda data: data.upper())])

    assert linked.read_bytes() == b'ABC'
    assert kept.read_bytes() == b'abc'


def test_a_function_that_raises_leaves_its_file_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / 'a.bin'
    path.write_bytes(b'abc')

    def refuse(_data: bytes) -> bytes:
        raise ValueError('no')

    with pytest.raises(ValueError, match='no'):
        rewrite_each([(path, refuse)])

    assert path.read_bytes() == b'abc'
