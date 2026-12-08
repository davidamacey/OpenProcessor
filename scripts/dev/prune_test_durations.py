#!/usr/bin/env python3
"""Drop the timings of tests whose file no longer exists from ``.test_durations``.

CI splits the offline suite into shards with pytest-split's ``least_duration`` algorithm, which prices
a test it has no timing for at the average of the known ones; timings of deleted tests only add
noise. This removes every id whose file (the part before ``::``) is gone and rewrites the file in
the layout pytest-split writes (indent 4, one id per line). A full regeneration is a wave job:
``pytest --store-durations --durations-path .test_durations`` ("Creating the .test_durations file" in
the pytest-split README).

    prune_test_durations.py [--durations FILE] [--root DIR] [--check]

``--check`` changes nothing and exits 1 when an id of a deleted file is still there.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def stale_ids(durations: dict[str, float], root: Path) -> list[str]:
    """The ids whose test file does not exist under ``root``."""
    present: dict[str, bool] = {}
    out = []
    for test_id in durations:
        path = test_id.split('::', 1)[0]
        if path not in present:
            present[path] = (root / path).is_file()
        if not present[path]:
            out.append(test_id)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--durations', type=Path, default=Path('.test_durations'))
    parser.add_argument('--root', type=Path, default=Path())
    parser.add_argument(
        '--check', action='store_true', help='report only; exit 1 when stale ids remain'
    )
    args = parser.parse_args(argv)

    durations = json.loads(args.durations.read_text(encoding='utf-8'))
    stale = set(stale_ids(durations, args.root))
    print(f'{len(stale)} of {len(durations)} ids name a file that is gone')
    if args.check:
        return 1 if stale else 0
    kept = {test_id: seconds for test_id, seconds in durations.items() if test_id not in stale}
    args.durations.write_text(json.dumps(kept, indent=4) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
