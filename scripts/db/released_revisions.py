#!/usr/bin/env python3
"""Checksums of the Alembic revisions an install has applied: once released, a revision never changes.

A revision's checksum is the SHA-256 over its file in ``src/db/migrations/versions/`` and every module of the
``src.db.migrations`` package it imports, directly or through another (its ``schema_00NN`` package, the shared
``schema_0010`` helpers, ``concurrent.py``), each by its path and bytes. An edit to any of them changes what the
revision would run on a fresh database while an install that already ran it keeps the old schema; that is
the drift ``0040_installed_catchup`` had to repair. A change goes into a NEW revision instead.

What the checksum cannot see: values a revision reads from outside the package at run time (closed lists in
``src/domain``, constants of ``src/db/models``, ``src/db/phone_marks.py``). A revision that needs a list
to stay as it was copies it into its own package (``schema_0034/changes.py``'s ``*_0034`` lists do this).

``tests/storage/test_released_revisions.py`` compares the list in ``RELEASED_FILE`` with the tree.

Usage:

    python3 scripts/db/released_revisions.py 0040_installed_catchup   # print the line to append
    python3 scripts/db/released_revisions.py --check                  # exit 1 on an in-place edit
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = REPO_ROOT / 'src' / 'db' / 'migrations'
VERSIONS = MIGRATIONS / 'versions'
RELEASED_FILE = MIGRATIONS / 'released_revisions.txt'
PACKAGE = 'src.db.migrations'


def revision_file(revision: str) -> Path:
    path = VERSIONS / f'{revision}.py'
    if not path.is_file():
        msg = f'no revision file {path.relative_to(REPO_ROOT)}'
        raise FileNotFoundError(msg)
    return path


def _module_file(module: str) -> Path | None:
    base = REPO_ROOT.joinpath(*module.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.is_file():
            return candidate
    return None


def _imported_modules(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            found.update(f'{node.module}.{alias.name}' for alias in node.names)
    return {m for m in found if m == PACKAGE or m.startswith(f'{PACKAGE}.')}


def files_of(revision: str) -> list[Path]:
    """The revision file and the package modules it reaches, sorted by path."""
    seen: set[Path] = set()
    todo = [revision_file(revision)]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for module in _imported_modules(path):
            target = _module_file(module)
            if target is not None:
                todo.append(target)
    return sorted(seen)


def checksum(revision: str) -> str:
    digest = hashlib.sha256()
    for path in files_of(revision):
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def read_released(path: Path = RELEASED_FILE) -> dict[str, str]:
    """``revision -> checksum`` of each line ``<revision> <sha256>``; ``#`` starts a comment."""
    released: dict[str, str] = {}
    for line in path.read_text().splitlines():
        body = line.split('#', 1)[0].strip()
        if body:
            revision, digest = body.split()
            released[revision] = digest
    return released


def changed(path: Path = RELEASED_FILE) -> list[str]:
    """The released revisions whose checksum no longer matches the tree."""
    return sorted(rev for rev, digest in read_released(path).items() if checksum(rev) != digest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        'revisions', nargs='*', help='revision ids to print a line for, e.g. 0040_installed_catchup'
    )
    parser.add_argument(
        '--check', action='store_true', help='exit 1 when a released revision changed'
    )
    args = parser.parse_args(argv)
    if args.check:
        bad = changed()
        for revision in bad:
            sys.stderr.write(f'released revision changed in place: {revision}\n')
        return 1 if bad else 0
    if not args.revisions:
        parser.error('name a revision, or pass --check')
    for revision in args.revisions:
        sys.stdout.write(f'{revision} {checksum(revision)}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
