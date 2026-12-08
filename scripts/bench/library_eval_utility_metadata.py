#!/usr/bin/env python3
"""Measure the utility-by-metadata rules on folders of photos: how many each rule catches.

Run it once on public utility photos (what the rule should catch) and once on everyday and portrait photos
(what it must not catch). Read-only: ExifTool reads the files, nothing is written.

    python -I scripts/bench/library_eval_utility_metadata.py <folder> [<folder> ...] [--names names.txt]

Per folder it prints the photo count, how many had a camera make or model, a Software tag, and how many
each rule of ``src/domain/utility_metadata.py`` caught (a photo counts under the first rule that fires).
``--names FILE`` reads one extra file name per line (for example the Commons titles of a set whose files
are stored under numeric names) and measures the ``file_name`` rule on them. ExifTool tags: Make
(IFD0 0x010f), Model (IFD0 0x0110), Software (IFD0 0x0131), ImageWidth/ImageHeight, FileName.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.domain.utility_metadata import utility_by_metadata


EXTENSIONS = ('jpg', 'jpeg', 'png', 'webp', 'heic')
TAGS = ('-Make', '-Model', '-Software', '-ImageWidth', '-ImageHeight', '-FileName')
TIMEOUT_S = 900


def read_folder(folder: Path) -> list[dict[str, object]]:
    cmd = ['exiftool', '-r', '-q', '-fast', '-json', '-n', *TAGS]
    for ext in EXTENSIONS:
        cmd += ['-ext', ext]
    done = subprocess.run(  # nosec B603  fixed argv list, no shell
        [*cmd, str(folder)], capture_output=True, check=True, timeout=TIMEOUT_S
    )
    rows: list[dict[str, object]] = json.loads(done.stdout or b'[]')
    return rows


def measure(rows: list[dict[str, object]]) -> Counter[str]:
    count: Counter[str] = Counter(total=len(rows))
    for r in rows:
        count['has_make_or_model'] += bool(r.get('Make') or r.get('Model'))
        count['has_software'] += bool(r.get('Software'))
        rule = utility_by_metadata(
            camera_make=str(r['Make']) if r.get('Make') else None,
            camera_model=str(r['Model']) if r.get('Model') else None,
            software=str(r['Software']) if r.get('Software') else None,
            file_name=str(r.get('FileName') or ''),
            width=int(r.get('ImageWidth') or 0),  # type: ignore[call-overload]
            height=int(r.get('ImageHeight') or 0),  # type: ignore[call-overload]
        )
        count[f'rule_{rule}' if rule else 'no_rule'] += 1
    return count


def measure_names(names: list[str]) -> Counter[str]:
    count: Counter[str] = Counter(total=len(names))
    for name in names:
        rule = utility_by_metadata(
            camera_make=None, camera_model=None, software=None, file_name=name, width=0, height=0
        )
        count[f'rule_{rule}' if rule else 'no_rule'] += 1
    return count


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('folders', nargs='*', type=Path)
    ap.add_argument('--names', type=Path, help='file with one extra file name per line')
    args = ap.parse_args(argv)
    for folder in args.folders:
        print(folder, dict(measure(read_folder(folder))))  # a command-line report
    if args.names:
        lines = [x for x in args.names.read_text(encoding='utf-8').splitlines() if x]
        print(args.names, dict(measure_names(lines)))  # a command-line report
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
