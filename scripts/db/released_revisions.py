#!/usr/bin/env python3
"""Checksums of the Alembic revisions an install has applied: once released, a revision never changes.

A revision's checksum is the SHA-256 over its file in ``src/db/migrations/versions/`` and every module of the
``src.db.migrations`` package it imports, directly or through another (its ``schema_00NN`` package, the shared
``schema_0010`` helpers, ``concurrent.py``) and the ``.sql`` files in the directories of those modules (the text a
module loads, ``schema_0011/txt_search_v070.sql``), each by its path and bytes. An edit to any of them changes what the
revision would run on a fresh database while an install that already ran it keeps the old schema; that is
the drift ``0040_installed_catchup`` had to repair. A change goes into a NEW revision instead.

What the checksum cannot see is anything a revision reads from outside the package at run time, which is why a
released revision reads none: ``tests/storage/test_released_revisions_self_contained.py`` fails on an import of
``src`` code outside ``src.db.migrations`` that is not on its short, reasoned allow-list, and on a file read from
outside the package. A list, pattern, bound, statement generator or SQL file a revision needs is written out in its
own package (``schema_0034/backup_policy.py``, ``schema_0019g/size_counters.py``, ``schema_0011/txt_search_v070.sql``).

``tests/storage/test_released_revisions.py`` compares the list in ``RELEASED_FILE`` with the tree.

``RELEASES`` names each published release: its tag, the head revision its install records, and the SHA-256 of
the schema dump it shipped (``engine/crates/op_db/schema/head.sql`` at the tag, kept byte for byte as
``tests/db/released_schemas/<tag>.sql``). The released set in ``RELEASED_FILE`` is exactly the latest release's
head and its ancestors, and ``tests/db/test_upgrade_from_release.py`` upgrades a database of that schema to the
code's head. When a release ships, docs/releases/RELEASE_CHECKLIST.md (step 12) adds it to all three.

Usage:

    python3 scripts/db/released_revisions.py 0040_installed_catchup   # print the line to append
    python3 scripts/db/released_revisions.py --check                  # exit 1 on an in-place edit or a release
                                                                       # whose head or schema dump is wrong
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final


REPO_ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = REPO_ROOT / 'src' / 'db' / 'migrations'
VERSIONS = MIGRATIONS / 'versions'
RELEASED_FILE = MIGRATIONS / 'released_revisions.txt'
PACKAGE = 'src.db.migrations'
RELEASED_SCHEMAS = REPO_ROOT / 'tests' / 'db' / 'released_schemas'


@dataclass(frozen=True)
class Release:
    """A published release: its tag, the head revision its install records, the SHA-256 of its schema dump."""

    tag: str
    head: str
    schema_sha256: str

    @property
    def schema(self) -> Path:
        return RELEASED_SCHEMAS / f'{self.tag}.sql'


#: Every published release an install may be on, oldest first; an upgrade starts from the last one.
RELEASES: Final = (
    Release(
        'v0.7.0',
        '0070_transcript_link_key',
        'd9e9a821268ccd467dfbdbd211ae4e954a90ba8f14f48d193f890c763a6fd17d',
    ),
)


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
    """The revision file, the package modules it reaches and the ``.sql`` files beside them, sorted by path."""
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
    for directory in {path.parent for path in seen}:
        seen.update(directory.glob('*.sql'))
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


def release_problems(path: Path = RELEASED_FILE) -> list[str]:
    """Each release whose head is not listed as released, or whose stored schema dump is not the one it shipped."""
    listed = read_released(path)
    problems = []
    for release in RELEASES:
        if release.head not in listed:
            problems.append(f'{release.tag}: its head {release.head} is not in {path.name}')
        if not release.schema.is_file():
            problems.append(f'{release.tag}: no schema dump {release.schema}')
        elif hashlib.sha256(release.schema.read_bytes()).hexdigest() != release.schema_sha256:
            problems.append(f'{release.tag}: {release.schema} is not the dump it shipped')
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        'revisions', nargs='*', help='revision ids to print a line for, e.g. 0040_installed_catchup'
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help='exit 1 when a released revision changed or a release head or schema dump is wrong',
    )
    args = parser.parse_args(argv)
    if args.check:
        bad = changed()
        for revision in bad:
            sys.stderr.write(f'released revision changed in place: {revision}\n')
        problems = release_problems()
        for problem in problems:
            sys.stderr.write(f'release: {problem}\n')
        return 1 if bad or problems else 0
    if not args.revisions:
        parser.error('name a revision, or pass --check')
    for revision in args.revisions:
        sys.stdout.write(f'{revision} {checksum(revision)}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
