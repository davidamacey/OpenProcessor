#!/usr/bin/env python3
"""Fetch GENKI-4K (4,000 face photos with a smile label and yaw, pitch and roll in radians).

Source: https://mplab.ucsd.edu/398/ , file ``media/genki4k.tar``. The page states no licence and asks
for the acknowledgement "The MPLab GENKI Database": the set is local only and only numbers leave it.
The tar holds ``README``, ``labels.txt`` (line N: ``smile yaw pitch roll`` for ``files/fileNNNN.jpg``)
and ``files/``. The first run pins the tar's SHA-256 in ``--manifest``; a later run checks it.

    fetch_genki4k.py --out DIR --manifest PIN.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import FetchError, load_pinned_manifest
from scripts.datasets.fetch_openalpr_endtoend import download_pinned, require_licence


URL = 'https://mplab.ucsd.edu/398/media/genki4k.tar'
LICENCE = 'no licence stated; acknowledgement "The MPLab GENKI Database" requested; local only'
FACES = 4000
FRONTAL_YAW = 0.35


def parse_labels(text: str) -> list[tuple[int, float, float, float]]:
    """``(smile, yaw, pitch, roll)`` per line.

    Raises:
        FetchError: a line is not four numbers, or a smile label is not 0 or 1.
    """
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if len(fields) != 4:
            raise FetchError(f'labels.txt line {number}: expected 4 fields, got {len(fields)}')
        smile = int(fields[0])
        if smile not in {0, 1}:
            raise FetchError(f'labels.txt line {number}: smile label {smile} is not 0 or 1')
        rows.append((smile, float(fields[1]), float(fields[2]), float(fields[3])))
    return rows


def check_layout(names: list[str], rows: list[tuple[int, float, float, float]]) -> None:
    """The tar holds one ``files/fileNNNN.jpg`` per label line, numbered from 1.

    Raises:
        FetchError: a photo of the sequence is missing (the message names it).
    """
    have = set(names)
    for n in range(1, len(rows) + 1):
        name = f'files/file{n:04d}.jpg'
        if name not in have:
            raise FetchError(f'{name} is missing for label line {n}')


def summarise(rows: list[tuple[int, float, float, float]]) -> dict[str, int]:
    """Faces, smiles and faces with ``|yaw| <= FRONTAL_YAW`` (numbers only)."""
    return {
        'faces': len(rows),
        'smile': sum(r[0] for r in rows),
        'frontal_abs_yaw_le_0.35': sum(1 for r in rows if abs(r[1]) <= FRONTAL_YAW),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args(argv)
    pin = load_pinned_manifest(args.manifest)
    pinned = pin is not None
    entries = pin or [{'path': 'genki4k.tar', 'url': URL}]
    done = download_pinned(entries, args.out / '_download', args.manifest, pinned=pinned)
    with tarfile.open(args.out / '_download' / done[0]['path']) as tar:
        tar.extractall(args.out, filter='data')
    rows = parse_labels((args.out / 'labels.txt').read_text(encoding='utf-8'))
    check_layout(
        sorted(p.relative_to(args.out).as_posix() for p in (args.out / 'files').iterdir()), rows
    )
    summary = summarise(rows)
    if summary['faces'] != FACES:
        raise FetchError(f'expected {FACES} faces, found {summary["faces"]}')
    print(json.dumps({**summary, 'licence': require_licence(LICENCE)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
