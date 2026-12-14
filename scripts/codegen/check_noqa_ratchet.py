#!/usr/bin/env python3
"""Pre-commit guard: the number of suppression comments per file may not grow.

A suppression marker is an exception, not a shortcut. Each marker kind has a baseline in
``baselines/`` (key = path, value = count of lines carrying the marker, then a reason):

* ``noqa``: the noqa comment in Python files (``noqa.txt``);
* ``type-ignore``: the type-ignore comment in Python files (``type_ignore.txt``);
* ``frontend``: ``eslint-disable``, ``svelte-ignore`` and ``@ts-expect-error`` in ``frontend/src``
  (``frontend_suppressions.txt``); ESLint itself reports a disable directive that no longer
  suppresses anything (``linterOptions.reportUnusedDisableDirectives`` in ``frontend/eslint.config.js``).

A new suppression needs a baseline bump that review sees; a baseline can only shrink otherwise (see
``_baseline.py``); ``--tighten`` lowers them.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _baseline


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINES = REPO_ROOT / 'scripts' / 'codegen' / 'baselines'
_PLACEHOLDER = 'suppressions recorded when the ratchet landed; fix or justify, then lower'


@dataclass(frozen=True)
class Marker:
    """One kind of suppression comment: where it is searched and the baseline that holds its debt."""

    name: str
    pattern: re.Pattern[str]
    pathspecs: tuple[str, ...]
    baseline: str


MARKERS = (
    Marker('noqa', re.compile(r'#\s*noqa\b', re.IGNORECASE), ('*.py',), 'noqa.txt'),
    Marker('type-ignore', re.compile(r'#\s*type:\s*ignore\b'), ('*.py',), 'type_ignore.txt'),
    Marker(
        'frontend',
        re.compile(r'eslint-disable|svelte-ignore|@ts-expect-error'),
        ('frontend/src/*.js', 'frontend/src/*.ts', 'frontend/src/*.svelte'),
        'frontend_suppressions.txt',
    ),
)


def marker_counts(root: Path, marker: Marker) -> dict[str, int]:
    """Lines carrying the marker per tracked file."""
    listing = subprocess.run(  # nosec B603 B607  fixed argv
        ['git', 'ls-files', '-z', '--', *marker.pathspecs],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    counts: dict[str, int] = {}
    for rel in filter(None, listing.split('\0')):
        path = root / rel
        if not path.is_file():
            continue
        n = sum(
            1
            for line in path.read_text(encoding='utf-8').splitlines()
            if marker.pattern.search(line)
        )
        if n:
            counts[rel] = n
    return counts


def _check(root: Path, baselines: Path, marker: Marker, *, tighten: bool) -> list[str]:
    current = marker_counts(root, marker)
    baseline = _baseline.load(baselines / marker.baseline)
    errors: list[str] = _baseline.compare(current, baseline, unit=f'{marker.name} line(s)')
    if tighten:
        changed = _baseline.tighten(baselines / marker.baseline, current, baseline)
        sys.stderr.write(f'tightened {changed} line(s) in {marker.baseline}\n')
        errors = [e for e in errors if 'new violation' in e or 'grew past' in e]
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--baselines', type=Path, default=BASELINES, help='Folder of the baselines.'
    )
    parser.add_argument('--tighten', action='store_true', help='Lower baseline values, drop stale.')
    parser.add_argument('--init', action='store_true', help='Write fresh baselines (one-time).')
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    if args.init:
        for marker in MARKERS:
            current = marker_counts(args.root, marker)
            (args.baselines / marker.baseline).write_text(
                ''.join(f'{k}\t{v}\t{_PLACEHOLDER}\n' for k, v in sorted(current.items())),
                encoding='utf-8',
            )
        return 0
    errors = [
        f'{marker.name}: {e}'
        for marker in MARKERS
        for e in _check(args.root, args.baselines, marker, tighten=args.tighten)
    ]
    if errors:
        sys.stderr.write(
            'ERROR: suppression ratchet failed. Fix the code instead of suppressing the rule; '
            'the baselines only shrink.\n'
        )
        for e in errors:
            sys.stderr.write(f'  {e}\n')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
