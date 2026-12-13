#!/usr/bin/env python3
"""Fail when the latest release is not an ancestor of the commit being pushed or released.

An integration branch that misses a release ships an upgrade that cannot start from it: v0.7.0
released the Alembic revisions ``0069_near_folds_fence`` and ``0070_transcript_link_key`` while
``int/v080`` reused both numbers for other changes, so an install on 0.7.0 could not upgrade. The rule
(docs/releases/RELEASE_CHECKLIST.md): after a release, merge ``main`` into every active integration
branch the same day. This check proves it was done.

The latest release is the highest ``vX.Y.Z`` tag of the repository (``git tag --list``, not
``git describe``: describe only sees tags HEAD already reaches, which is the very case to catch).
Every dated release heading of ``CHANGELOG.md`` (``## [X.Y.Z] - YYYY-MM-DD``) must have its tag here,
so a clone that never fetched the tags fails closed instead of passing; the version being cut (the
``VERSION`` file) is the one heading allowed to have no tag yet.

Modes:

* default: check ``--rev`` (default ``HEAD``) whatever the branch; the release preflight runs this.
* ``--pre-push``: the pre-commit ``pre-push`` hook. It reads ``PRE_COMMIT_REMOTE_BRANCH`` and
  ``PRE_COMMIT_TO_REF``, which pre-commit 4.6 sets for a ``pre-push`` hook (``pre_commit/commands/run.py``;
  https://pre-commit.com/#pre-commit-during-push), and checks only a push to an integration branch
  (``refs/heads/int/...``); every other push passes.

Exit codes: 0 the release is an ancestor (or nothing to check), 1 it is not, 2 the check cannot
decide (no release tag, a dated release without its tag, not a git checkout).

Usage:

    python3 scripts/release/check_release_ancestry.py                  # HEAD
    python3 scripts/release/check_release_ancestry.py --rev int/v080
    python3 scripts/release/check_release_ancestry.py --pre-push       # from the pre-push hook
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_PREFIX = 'refs/heads/int/'
_TAG = re.compile(r'^v(\d+)\.(\d+)\.(\d+)$')
_RELEASE_HEADING = re.compile(r'^## \[(\d+\.\d+\.\d+)\] - \d{4}-\d{2}-\d{2}\b', re.MULTILINE)
GIT_TIMEOUT_S = 30


class UndecidedError(RuntimeError):
    """The check cannot say yes or no; the message says what to do."""


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
            ['git', *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UndecidedError(f'git {" ".join(args)} did not run: {exc}') from exc


def release_tags(root: Path) -> dict[tuple[int, int, int], str]:
    done = git(root, 'tag', '--list', 'v*')
    if done.returncode != 0:
        raise UndecidedError(f'git tag --list failed: {done.stderr.strip()}')
    tags: dict[tuple[int, int, int], str] = {}
    for name in done.stdout.split():
        m = _TAG.match(name)
        if m:
            tags[(int(m[1]), int(m[2]), int(m[3]))] = name
    return tags


def dated_releases(root: Path) -> list[str]:
    path = root / 'CHANGELOG.md'
    return _RELEASE_HEADING.findall(path.read_text(encoding='utf-8')) if path.is_file() else []


def version_being_cut(root: Path) -> str:
    path = root / 'VERSION'
    return path.read_text(encoding='utf-8').strip().removeprefix('v') if path.is_file() else ''


def latest_release(root: Path) -> str:
    """The highest release tag, after checking that no dated release lacks its tag."""
    tags = release_tags(root)
    have = {name.removeprefix('v') for name in tags.values()}
    cutting = version_being_cut(root)
    missing = [v for v in dated_releases(root) if v not in have and v != cutting]
    if missing:
        raise UndecidedError(
            f'CHANGELOG.md lists release(s) {", ".join(missing)} with no v-tag in this clone; '
            'fetch the tags (git fetch --tags origin) and run again'
        )
    if not tags:
        raise UndecidedError(
            'no vX.Y.Z tag in this clone; fetch the tags (git fetch --tags origin)'
        )
    return tags[max(tags)]


def check(root: Path, rev: str) -> tuple[bool, str]:
    """``(ok, message)`` for whether the latest release tag is an ancestor of ``rev``."""
    tag = latest_release(root)
    if git(root, 'rev-parse', '--verify', '--quiet', f'{rev}^{{commit}}').returncode != 0:
        raise UndecidedError(f'{rev} is not a commit here')
    done = git(root, 'merge-base', '--is-ancestor', f'{tag}^{{commit}}', rev)
    if done.returncode == 0:
        return True, f'{tag} is an ancestor of {rev}'
    if done.returncode == 1:
        return False, (
            f'{tag} is not an ancestor of {rev}: merge the release into this branch first '
            f'(git merge --no-ff origin/main; docs/releases/RELEASE_CHECKLIST.md, step 12)'
        )
    raise UndecidedError(f'git merge-base --is-ancestor failed: {done.stderr.strip()}')


def pushed_rev(environ: Mapping[str, str]) -> str | None:
    """The commit a push sends to an integration branch, or ``None`` for any other push."""
    branch = environ.get('PRE_COMMIT_REMOTE_BRANCH', '')
    if not branch.startswith(INTEGRATION_PREFIX):
        return None
    return environ.get('PRE_COMMIT_TO_REF') or 'HEAD'


def main(argv: list[str] | None = None, root: Path = REPO_ROOT) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--rev', default='HEAD', help='the commit to check (default HEAD)')
    mode.add_argument(
        '--pre-push',
        action='store_true',
        help='check only a push to refs/heads/int/* (reads the pre-commit push variables)',
    )
    args = parser.parse_args(argv)
    rev = pushed_rev(os.environ) if args.pre_push else args.rev
    if rev is None:
        return 0
    try:
        ok, message = check(root, rev)
    except UndecidedError as exc:
        sys.stderr.write(f'release ancestry: cannot decide: {exc}\n')
        return 2
    (sys.stdout if ok else sys.stderr).write(f'release ancestry: {message}\n')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
