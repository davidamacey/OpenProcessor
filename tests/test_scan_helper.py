"""``tests/_scan.scanned`` refuses an empty scan, so a repo-tree guard cannot pass on zero files."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _scan import EmptyScanError, scanned


if TYPE_CHECKING:
    from pathlib import Path


def test_a_scan_that_matches_nothing_raises(tmp_path: Path) -> None:
    (tmp_path / 'a.txt').write_text('x')
    with pytest.raises(EmptyScanError, match=r'\*\*/\*\.py matched no file'):
        scanned(tmp_path, '**/*.py')


def test_a_scan_returns_the_matching_files_sorted_and_skips_folders(tmp_path: Path) -> None:
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'b.py').write_text('x')
    (tmp_path / 'a.py').write_text('x')
    (tmp_path / 'dir.py').mkdir()
    assert scanned(tmp_path, '**/*.py') == [tmp_path / 'a.py', tmp_path / 'sub' / 'b.py']
