"""Repo-tree scans for tests that guard a rule over files: a scan that finds nothing fails.

A test that walks the tree and asserts "no file does X" passes forever when the walk matches no file
(a moved folder, a renamed suffix). ``scanned`` and ``sources`` raise instead of returning an empty list.

Guards that read the same tree share one index per process (``functools.cache``, the Python library reference):
the sorted file list, each file's text and each file's syntax tree are built once, not once per test. One
``ast.parse`` of the 3,745 files of ``src`` and ``scripts`` costs 6 s; a substring test on their text 0.3 s, so a
guard that looks for a name asks ``spelling(name, ...)`` and parses only the files that spell it. The index is
read-only: a test that writes a file under a scanned top calls ``sources.cache_clear()`` (and ``text``/``parsed``
``cache_clear()``) first, or scans a ``tmp_path`` it owns. The trees are shared: a test must not mutate a node.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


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


@functools.cache
def sources(*tops: Path | str, pattern: str = '*.py') -> tuple[Path, ...]:
    """The sorted files under each top (a path, or a string relative to the repo root) that match ``pattern``.

    The walk is recursive, like ``Path.rglob``; a top that is itself a file counts as one file when it matches.
    Cached per process, so every guard over the same tops shares one walk.

    Raises:
        EmptyScanError: nothing matched in any top.
    """
    found: set[Path] = set()
    for top in tops:
        base = top if isinstance(top, Path) else REPO_ROOT / top
        if base.is_file():
            if base.match(pattern):
                found.add(base)
        else:
            found.update(p for p in base.rglob(pattern) if p.is_file())
    if not found:
        raise EmptyScanError(
            f'{[str(t) for t in tops]}/{pattern} matched no file: the scan guards nothing'
        )
    return tuple(sorted(found))


@functools.cache
def text(path: Path) -> str:
    """The UTF-8 text of ``path``, read once per process."""
    return path.read_text(encoding='utf-8')


@functools.cache
def parsed(path: Path) -> ast.Module:
    """The syntax tree of ``path``, parsed once per process; shared, so never mutate a node."""
    return ast.parse(text(path), filename=str(path))


def spelling(needle: str, *tops: Path | str, pattern: str = '*.py') -> tuple[Path, ...]:
    """The files of ``sources(*tops)`` whose text contains ``needle``; possibly none.

    A name, an import or a dict key is spelled in the source, so a guard that looks for one parses only these.
    """
    return tuple(p for p in sources(*tops, pattern=pattern) if needle in text(p))
