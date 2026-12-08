#!/usr/bin/env python3
"""Capture the golden set's uint8 model inputs from a pinned image manifest (plan section 7).

    capture_inputs.py --set coco_va_200 --pin scripts/datasets/manifests/coco_va_200.json \\
        --images /path/to/images --size 640 \\
        --out artifacts_local/native_runtime/reference [--limit 64] [--manifest tests/native/reference_manifest.json]

Every image is checked against the pin, letterboxed with the product's Python reference
(``scripts.bench.letterbox.letterbox_to_square``, fill 114) and stacked into one uint8 array
``images`` of shape (N, 3, size, size) in ``<out>/<set>.npz`` together with ``scale`` and ``pad``
(the letterbox, needed to undo it). The tracked reference manifest gets one entry per image (id,
sha256 of the captured array, dtype, shape); the arrays themselves are never tracked.

Only the letterboxed-image kind is captured here. Face crops, OCR lines and prompt sets are captured
by the model cards that own their preprocessing, with the same ``--manifest`` file. Owed to wave 1:
the real run (needs the pinned public images on disk).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.native_parity._common import (
    MANIFEST_PATH,
    MANIFEST_SCHEMA,
    GateInputError,
    save_npz,
    sha256_array,
    validate_reference_manifest,
    write_json,
)


def letterbox_all(
    rows: list[dict[str, Any]], images_dir: Path, size: int
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Letterbox every pinned image; returns the arrays and the manifest entries."""
    from PIL import Image

    from scripts.bench.letterbox import letterbox_to_square

    chw: list[np.ndarray] = []
    scales: list[float] = []
    pads: list[tuple[float, float]] = []
    entries: list[dict[str, Any]] = []
    for row in rows:
        with Image.open(images_dir / row['file_name']) as img:
            arr, scale, pad = letterbox_to_square(img.convert('RGB'), size)
        chw.append(arr[0])
        scales.append(scale)
        pads.append(pad)
        entries.append(
            {
                'id': row['file_name'],
                'sha256': sha256_array(arr[0]),
                'dtype': 'uint8',
                'shape': list(arr[0].shape),
            }
        )
    arrays: dict[str, np.ndarray] = {
        'images': np.stack(chw).astype(np.uint8),
        'scale': np.asarray(scales, dtype=np.float64),
        'pad': np.asarray(pads, dtype=np.float64),
    }
    return arrays, entries


def update_manifest(path: Path, name: str, source: str, entries: list[dict[str, Any]]) -> None:
    doc: dict[str, Any] = (
        json.loads(path.read_text(encoding='utf-8'))
        if path.is_file()
        else {'schema': MANIFEST_SCHEMA, 'sets': {}}
    )
    doc['sets'][name] = {'source': source, 'count': len(entries), 'entries': entries}
    validate_reference_manifest(doc)
    write_json(path, doc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--set', required=True, dest='set_name', help='name of the golden set')
    parser.add_argument('--pin', required=True, type=Path, help='pinned bench-set manifest')
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--limit', type=int, help='first N rows only')
    parser.add_argument('--out', required=True, type=Path, help='folder of the captured arrays')
    parser.add_argument('--manifest', type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)

    from scripts.datasets import bench_set

    try:
        pin = bench_set.load_pin(args.pin)
        problems = bench_set.verify_images(pin, args.images)
        if problems:
            raise GateInputError(f'images differ from the pin: {problems[:5]}')
        rows = pin['images'][: args.limit] if args.limit else pin['images']
        if not rows:
            raise GateInputError('no images to capture')
        arrays, entries = letterbox_all(rows, args.images, args.size)
    except (GateInputError, bench_set.FetchError) as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2
    save_npz(args.out / f'{args.set_name}.npz', arrays)
    update_manifest(args.manifest, args.set_name, pin['manifest_sha256'], entries)
    print(f'captured {len(entries)} images of {args.set_name} into {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
