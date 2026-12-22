#!/usr/bin/env python3
"""Generate the public roadmap data from the feature index.

The one source is the table of the section "Features: in 0.8.0 and after" in
``docs/design/README.md`` (columns Feature, Status, Theme, Plan, Issue). It becomes
``docs-site/src/data/roadmap.json``, which the ``/roadmap`` page renders: one group per status,
with its themes and its features.

Usage:
    build_roadmap.py            write docs-site/src/data/roadmap.json
    build_roadmap.py --check    exit 1 when the committed file differs from the index
    --index PATH, --out PATH    other input and output files (tests)

``scripts/docs/check_docs_vs_code.py`` runs the check. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX = REPO_ROOT / 'docs' / 'design' / 'README.md'
OUT = REPO_ROOT / 'docs-site' / 'src' / 'data' / 'roadmap.json'
SECTION = '## Features: in 0.8.0 and after'
COLUMNS = ['Feature', 'Status', 'Theme', 'Plan', 'Issue']
REPO_URL = 'https://github.com/davidamacey/OpenProcessor'
NOTE = (
    'Generated from the feature index in docs/design/README.md. Only "Shipped" is in a release; '
    'everything else may change after measurement, and no date is promised.'
)
#: status in the table -> (group title, stage of the page, one sentence)
GROUPS = {
    'shipped in 0.8.0': ('v0.8.0', 'shipped', 'In the 0.8.0 release.'),
    'next': ('Next', 'next', 'Planned for the release after 0.8.0.'),
    'later': ('Later', 'later', 'Planned, not assigned to a release.'),
    'research': ('Research', 'research', 'Open questions; nothing is promised.'),
    'parked (failed its bar)': ('Parked', 'parked', 'Measured, and below the bar set for it.'),
}


class FeatureIndexError(ValueError):
    """The feature index cannot be read."""


def rows(text: str) -> list[list[str]]:
    """The data rows of the feature index table."""
    lines = text.splitlines()
    if SECTION not in lines:
        raise FeatureIndexError(f'no section {SECTION!r} in the feature index')
    table: list[list[str]] = []
    for line in lines[lines.index(SECTION) + 1 :]:
        if line.startswith('## '):
            break
        if line.startswith('|'):
            table.append([cell.strip() for cell in line.strip().strip('|').split('|')])
    if not table or table[0] != COLUMNS:
        raise FeatureIndexError(f'the section {SECTION!r} needs a table with the columns {COLUMNS}')
    return table[2:]


def build(text: str) -> dict[str, object]:
    """The roadmap document for the index ``text``."""
    features: dict[str, list[str]] = {status: [] for status in GROUPS}
    themes: dict[str, list[str]] = {status: [] for status in GROUPS}
    for row in rows(text):
        if len(row) != len(COLUMNS):
            raise FeatureIndexError(f'a row needs 5 columns: {row}')
        name, status, theme, _plan, issue = row
        if status not in GROUPS:
            raise FeatureIndexError(f'unknown status {status!r} of feature {name!r}')
        numbers = re.findall(r'#\d+', issue)
        features[status].append(f'{name} ({", ".join(numbers)})' if numbers else name)
        if theme not in themes[status]:
            themes[status].append(theme)
    releases = [
        {
            'version': version,
            'headline': '; '.join(themes[status]),
            'stage': stage,
            'summary': summary,
            'items': features[status],
        }
        for status, (version, stage, summary) in GROUPS.items()
        if features[status]
    ]
    return {'repo': REPO_URL, 'note': NOTE, 'releases': releases}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n', 1)[0])
    parser.add_argument('--check', action='store_true', help='fail when the file is stale')
    parser.add_argument('--index', type=Path, default=INDEX)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args(argv)
    wanted = json.dumps(build(args.index.read_text(encoding='utf-8')), indent=2) + '\n'
    if not args.check:
        args.out.write_text(wanted, encoding='utf-8')
        return 0
    if args.out.is_file() and args.out.read_text(encoding='utf-8') == wanted:
        return 0
    sys.stderr.write(f'{args.out} is stale: run scripts/docs/build_roadmap.py\n')
    return 1


if __name__ == '__main__':
    sys.exit(main())
