#!/usr/bin/env python3
"""Fetch the Open Images V7 human-verified photos of four utility classes.

Classes (resolved by display name in the class-description file): Screenshot, Whiteboard, Document
and Receipt. A photo is kept when its label row has ``Confidence`` 1 (a human-verified positive) in
the validation or test label file and its own ``License`` in the image list is a CC BY link
(``https://creativecommons.org/licenses/by/<version>/``; NC, ND and SA links are dropped). At most
``--per-class`` photos per class, in ImageID order; no negatives. Annotations are CC BY 4.0
(https://storage.googleapis.com/openimages/web/factsfigures_v7.html); each image's own licence is
recorded in ``labels.csv`` (path, source, class, confidence, licence).

The image lists (``oi_validation_images.csv``, ``oi_test_images.csv``) are the ones already in the
register row ``datasets_cache``; pass its folder, read only, as ``--lists-dir``. The label files are
downloaded to ``<out>/_cache``. The first run writes the pin
(``--manifest``: ImageID, split, class, licence, SHA-256); a later run downloads the pinned photos
and checks every hash. ``--limit`` keeps the first N photos and writes no pin (dry run).

    fetch_utility_photos.py --out DIR --lists-dir LISTS_DIR --manifest PIN.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import (
    FetchError,
    download,
    load_pinned_manifest,
    sha256_file,
    write_csv,
    write_json,
)
from scripts.datasets.fetch_openalpr_endtoend import require_licence
from scripts.datasets.fetch_openimages_plates import IMAGE_DOWNLOAD_TMPL, fetch_csv_text


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_utility_photos')

LICENCE = 'annotations CC BY 4.0; images CC BY per image (labels.csv holds each licence)'
BASE = 'https://storage.googleapis.com/openimages/v7/'
CLASS_URL = BASE + 'oidv7-class-descriptions.csv'
LABEL_URL = {
    'validation': BASE + 'oidv7-val-annotations-human-imagelabels.csv',
    'test': BASE + 'oidv7-test-annotations-human-imagelabels.csv',
}
CLASSES = ('Screenshot', 'Whiteboard', 'Document', 'Receipt')
CC_BY = re.compile(r'^https://creativecommons\.org/licenses/by/\d(\.\d)?/?$')
LABEL_FIELDS = ('path', 'source', 'class', 'confidence', 'licence')


def resolve_classes(class_csv: str) -> dict[str, str]:
    """``LabelName -> DisplayName`` for :data:`CLASSES`.

    Raises:
        FetchError: a class name is not in the file.
    """
    wanted = set(CLASSES)
    found = {
        row['LabelName']: row['DisplayName']
        for row in csv.DictReader(io.StringIO(class_csv))
        if row['DisplayName'] in wanted
    }
    missing = wanted - set(found.values())
    if missing:
        raise FetchError(f'class names not found: {sorted(missing)}')
    return found


def verified_positives(label_csv: str, mids: dict[str, str]) -> list[tuple[str, str, str]]:
    """``(ImageID, class name, Source)`` for rows of ``mids`` with ``Confidence`` 1."""
    return [
        (row['ImageID'], mids[row['LabelName']], row['Source'])
        for row in csv.DictReader(io.StringIO(label_csv))
        if row['LabelName'] in mids and float(row['Confidence']) == 1.0
    ]


def licences(images_csv: str) -> dict[str, str]:
    """``ImageID -> License`` from an image-list file."""
    return {row['ImageID']: row['License'] for row in csv.DictReader(io.StringIO(images_csv))}


def select(
    positives: list[tuple[str, str, str]], licence_of: dict[str, str], split: str, per_class: int
) -> list[dict[str, Any]]:
    """The CC BY positives of one split, ImageID order, at most ``per_class`` per class."""
    kept: list[dict[str, Any]] = []
    count: Counter[str] = Counter()
    for image_id, name, source in sorted(positives):
        licence = licence_of.get(image_id, '')
        if not CC_BY.match(licence) or count[name] >= per_class:
            continue
        count[name] += 1
        kept.append(
            {
                'image_id': image_id,
                'split': split,
                'class': name,
                'source': source,
                'licence': licence,
            }
        )
    return kept


def merge_splits(parts: list[list[dict[str, Any]]], per_class: int) -> list[dict[str, Any]]:
    """Validation then test rows, cut to ``per_class`` per class over both splits."""
    count: Counter[str] = Counter()
    out = []
    for row in (r for part in parts for r in part):
        if count[row['class']] < per_class:
            count[row['class']] += 1
            out.append(row)
    return out


def build_selection(args: argparse.Namespace) -> list[dict[str, Any]]:
    cache = args.out / '_cache'
    mids = resolve_classes(fetch_csv_text(CLASS_URL, cache, 'class_descriptions.csv'))
    parts = []
    for split, url in LABEL_URL.items():
        labels = fetch_csv_text(url, cache, f'{split}_human_imagelabels.csv')
        lists = args.lists_dir / f'oi_{split}_images.csv'
        if not lists.is_file():
            raise FetchError(f'the image list {lists} is missing')
        parts.append(
            select(
                verified_positives(labels, mids),
                licences(lists.read_text(encoding='utf-8')),
                split,
                args.per_class,
            )
        )
    return merge_splits(parts, args.per_class)


def run(args: argparse.Namespace) -> dict[str, Any]:
    pin = load_pinned_manifest(args.manifest)
    rows = pin if pin is not None and args.limit is None else build_selection(args)
    rows = rows[: args.limit]
    for row in rows:
        dest = args.out / 'images' / row['split'] / f'{row["image_id"]}.jpg'
        download(
            IMAGE_DOWNLOAD_TMPL.format(split=row['split'], image_id=row['image_id']),
            dest,
            expected_sha256=row.get('sha256'),
        )
        row['sha256'] = sha256_file(dest)
    write_csv(
        args.out / 'labels.csv',
        (
            {
                'path': f'images/{r["split"]}/{r["image_id"]}.jpg',
                'source': r['source'],
                'class': r['class'],
                'confidence': 1,
                'licence': r['licence'],
            }
            for r in rows
        ),
        LABEL_FIELDS,
    )
    if pin is None and args.limit is None:
        write_json(args.manifest, rows)
    return {
        'per_class': dict(Counter(r['class'] for r in rows)),
        'licence': require_licence(LICENCE),
        'image_licences': dict(Counter(r['licence'] for r in rows)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lists-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--per-class', type=int, default=150)
    parser.add_argument('--limit', type=int, default=None, help='dry run: first N photos')
    print(json.dumps(run(parser.parse_args(argv)), sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
