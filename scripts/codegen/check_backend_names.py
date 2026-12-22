#!/usr/bin/env python3
"""Pre-commit guard: the removed model server's name stays out of the product.

The frame engine is the one model server; a model's name as served is ``served_name``. The old server's
name (``triton``, any case) fails in every tracked file's text and in every tracked file's name, unless
``scripts/codegen/backend_names_allowlist.txt`` allows it.

An allow entry is three tab-separated columns: ``<path glob>``, ``<line regex>``, ``<reason>``. In the
glob ``*`` also crosses ``/``. The second column says what is allowed in the matching paths:

* ``-``                        the whole file, and its name
* ``@released-before-X.Y.Z``   the lines from the first ``## [a.b.c]`` heading below that version on (a
                               changelog's released sections)
* a regular expression         only what it matches: the matches are cut out of the line, and the line
                               passes when the old name is gone from the rest, so an allowed spelling
                               never covers another one beside it

An entry that covers nothing fails the check, so the list only shrinks.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = REPO_ROOT / 'scripts' / 'codegen' / 'backend_names_allowlist.txt'

OLD_NAME = 'triton'
_OLD_NAME_RE = re.compile(OLD_NAME, re.IGNORECASE)
_WHOLE_FILE = '-'
_RELEASED = '@released-before-'
_HEADING = re.compile(r'^## \[(\d+)\.(\d+)\.(\d+)\]')
_TIMEOUT_S = 60


@dataclass
class Entry:
    glob: str
    rule: str
    reason: str
    used: bool = False

    def covers(self, path: str) -> bool:
        # A route folder is named `[project]`, which fnmatch reads as a character class.
        return path == self.glob or fnmatch.fnmatchcase(path, self.glob)

    def released_below(self) -> tuple[int, int, int] | None:
        if not self.rule.startswith(_RELEASED):
            return None
        major, minor, patch = self.rule.removeprefix(_RELEASED).split('.')
        return int(major), int(minor), int(patch)


def load_allowlist(path: Path) -> list[Entry]:
    entries: list[Entry] = []
    for number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not raw.strip() or raw.startswith('#'):
            continue
        parts = [part.strip() for part in raw.split('\t')]
        if len(parts) != 3 or not all(parts):
            msg = f'{path}:{number}: want "<glob><TAB><regex or -><TAB><reason>", got {raw!r}'
            raise ValueError(msg)
        entries.append(Entry(glob=parts[0], rule=parts[1], reason=parts[2]))
    return entries


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv, no shell; git from PATH
        ['git', *args],
        cwd=root,
        capture_output=True,
        timeout=_TIMEOUT_S,
        check=False,
    )
    if done.returncode not in (0, 1):
        msg = (
            f'git {args[0]} failed (exit {done.returncode}): {done.stderr.decode(errors="replace")}'
        )
        raise RuntimeError(msg)
    # Decoded here, not by subprocess: universal newlines would split a line that holds a bare CR.
    return done.stdout.decode('utf-8', errors='replace')


def _released_from(root: Path, path: str, below: tuple[int, int, int]) -> int | None:
    """The line number of the first heading of a release below ``below``, or None."""
    text = (root / path).read_text(encoding='utf-8', errors='replace')
    for number, line in enumerate(text.split('\n'), start=1):
        found = _HEADING.match(line)
        if found and (int(found[1]), int(found[2]), int(found[3])) < below:
            return number
    return None


def _line_allowed(root: Path, path: str, number: int, text: str, entries: list[Entry]) -> bool:
    rest = text
    for entry in entries:
        below = entry.released_below()
        if entry.rule == _WHOLE_FILE:
            entry.used = True
            return True
        if below is not None:
            start = _released_from(root, path, below)
            if start is not None and number >= start:
                entry.used = True
                return True
            continue
        rest, count = re.subn(entry.rule, '', rest)
        if count:
            entry.used = True
    return not _OLD_NAME_RE.search(rest)


def _name_allowed(entries: list[Entry]) -> bool:
    for entry in entries:
        if entry.rule == _WHOLE_FILE:
            entry.used = True
            return True
    return False


def check(root: Path, allowlist_path: Path) -> list[str]:
    """Every hit the allow list does not cover, then every entry that covers nothing."""
    allowlist = load_allowlist(allowlist_path)
    covering: dict[str, list[Entry]] = {}

    def entries_for(path: str) -> list[Entry]:
        if path not in covering:
            covering[path] = [entry for entry in allowlist if entry.covers(path)]
        return covering[path]

    problems = [
        f'{path}: the file name'
        for path in _git(root, 'ls-files', '-z').split('\0')
        if _OLD_NAME_RE.search(path) and not _name_allowed(entries_for(path))
    ]
    # The allow list spells what it allows, so it is not searched.
    own = f':(exclude){allowlist_path.relative_to(root).as_posix()}'
    found = _git(root, 'grep', '-n', '-I', '-i', '-z', '-e', OLD_NAME, '--', '.', own)
    for record in found.split('\n'):
        if not record:
            continue
        path, number, text = record.split('\0', 2)
        if not _line_allowed(root, path, int(number), text, entries_for(path)):
            problems.append(f'{path}:{number}: {text}')
    problems += [
        f'{allowlist_path.name}: the entry {entry.glob} {entry.rule} ({entry.reason}) covers nothing; remove it'
        for entry in allowlist
        if not entry.used
    ]
    return problems


def main() -> int:
    problems = check(REPO_ROOT, ALLOWLIST_PATH)
    if not problems:
        return 0
    print('\n'.join(problems), file=sys.stderr)
    print(
        "\nSay 'frame engine' for the server and 'served_name' for a model's name as served. A deliberate "
        f'exception goes into {ALLOWLIST_PATH.relative_to(REPO_ROOT)} with a reason.',
        file=sys.stderr,
    )
    return 1


if __name__ == '__main__':
    sys.exit(main())
