"""The public photo list of the footprint bars (plan section 11.1): the first 50,000 file names of COCO
train2017 in sorted order. The 10,000-photo run uses the first 10,000 lines of the same file.

    .venv/bin/python scripts/bench/footprint/photo_list.py build --annotations instances_train2017.json
    .venv/bin/python scripts/bench/footprint/photo_list.py check

``build`` writes ``footprint_photos_50000.txt`` and ``footprint_photos_50000.sha256`` (``sha256sum``
format) next to ``footprint_bars.tsv``; ``check`` verifies the list against that file. The 20 MP photos
of the plan are the existing pinned set ``scripts/datasets/manifests/commons_hires_500.json``, not part
of this list. The annotations are COCO's own ``annotations_trainval2017.zip`` (``scripts/datasets/coco_fetch.py`` pins it). Public data
only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Final


BENCH: Final = Path(__file__).resolve().parents[1]
LIST: Final = BENCH / 'footprint_photos_50000.txt'
SUMS: Final = BENCH / 'footprint_photos_50000.sha256'
COUNT: Final = 50_000


def first_names(annotations: Path, count: int = COUNT) -> list[str]:
    """The first ``count`` ``file_name`` values of a COCO ``instances_*.json``, sorted."""
    images = json.loads(annotations.read_text(encoding='utf-8'))['images']
    names = sorted({str(i['file_name']) for i in images})
    if len(names) < count:
        msg = f'{annotations} lists {len(names)} images, fewer than {count}'
        raise ValueError(msg)
    return names[:count]


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(names: list[str], list_path: Path = LIST, sums_path: Path = SUMS) -> str:
    list_path.write_text(''.join(f'{n}\n' for n in names), encoding='utf-8')
    digest = sha256_of(list_path)
    sums_path.write_text(f'{digest}  {list_path.name}\n', encoding='utf-8')
    return digest


def verify(list_path: Path = LIST, sums_path: Path = SUMS, count: int = COUNT) -> None:
    """Raise ``ValueError`` when the list is not the committed one: wrong digest, count or order."""
    want, _, name = sums_path.read_text().strip().partition('  ')
    if name != list_path.name or sha256_of(list_path) != want:
        msg = f'{list_path.name} does not match {sums_path.name}'
        raise ValueError(msg)
    names = list_path.read_text().splitlines()
    if len(names) != count or names != sorted(set(names)):
        msg = f'{list_path.name} must hold {count} sorted, distinct names'
        raise ValueError(msg)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--annotations', type=Path, required=True)
    sub.add_parser('check')
    args = p.parse_args(argv)
    if args.cmd == 'build':
        print(write(first_names(args.annotations)))
    else:
        verify()
        print('ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
