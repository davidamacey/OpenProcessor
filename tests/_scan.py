"""Repo-tree scans for tests that guard a rule over files: a scan that finds nothing fails.

A test that walks the tree and asserts "no file does X" passes forever when the walk matches no file
(a moved folder, a renamed suffix). ``scanned`` raises instead of returning an empty list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


class EmptyScanError(AssertionError):
    """The scan matched no file: the guard it feeds would pass without checking anything."""


def scanned(root: Path, pattern: str) -> list[Path]:
    """The sorted files under ``root`` that match the recursive glob ``pattern``; at least one.

    Raises:
        EmptyScanError: nothing matched, so a test over the result would assert on nothing.
    """
    found = sorted(p for p in root.glob(pattern) if p.is_file())
    if not found:
        raise EmptyScanError(f'{root}/{pattern} matched no file: the scan guards nothing')
    return found
