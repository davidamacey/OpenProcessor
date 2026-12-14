#!/usr/bin/env python3
"""Build the val2017-only 2,000-photo pin the bench accuracy step scores (plan 05 section 5.2).

``coco_bench_2000.json`` mixes val2017 and train2017 photos, but the accuracy gate's ground truth is
``instances_val2017.json`` only (``scripts/research/bench3/gt.py`` refuses any other id). This pin keeps every val2017
photo of that selection and tops it up with a seeded draw from the rest of val2017, so it is deterministic. Each row
carries the file's sha256 and byte count; ``manifest_sha256`` is the hash of the canonical JSON of the rows.

    python -m scripts.datasets.coco_val_pin --val-manifest <coco_val2017.manifest.json> \\
        --out scripts/datasets/manifests/coco_val2017_2000.json

``--val-manifest`` is the per-file listing of a local val2017 copy: a JSON object whose ``files`` rows are
``[relative path, bytes, sha256]``. Offline; no network, no GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


SCHEMA = 1
SEED = 20261009
SIZE = 2000
ROOT = Path(__file__).resolve().parents[2]
BASE_MANIFEST = ROOT / 'scripts/datasets/manifests/coco_bench_2000.json'
SPLIT = 'val2017'


def rows_hash(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()


def build(
    base: dict[str, Any],
    val_files: list[tuple[str, int, str]],
    *,
    size: int = SIZE,
    seed: int = SEED,
) -> dict[str, Any]:
    """The pin: every val2017 photo of ``base``, then a seeded draw from the other val2017 photos, sorted by name."""
    val = {
        p.rsplit('/', 1)[-1]: (nbytes, digest)
        for p, nbytes, digest in val_files
        if p.startswith(f'{SPLIT}/')
    }
    if size > len(val):
        raise ValueError(f'val2017 holds only {len(val)} photos, asked for {size}')
    keep = sorted(r['file_name'] for r in base['images'] if r['split'] == SPLIT)
    missing = [n for n in keep if n not in val]
    if missing:
        raise ValueError(f'val2017 photos of the base selection not in the listing: {missing[:5]}')
    rest = sorted(set(val) - set(keep))
    random.Random(seed).shuffle(rest)
    names = sorted(keep + rest[: size - len(keep)])
    rows = [
        {
            'image_id': int(n.split('.')[0]),
            'file_name': n,
            'split': SPLIT,
            'bytes': val[n][0],
            'sha256': val[n][1],
        }
        for n in names
    ]
    return {
        'schema': SCHEMA,
        'note': (
            f'val2017 only (ground truth: instances_val2017.json); {len(keep)} from coco_bench_2000 '
            f'plus {len(rows) - len(keep)} by seed {seed}'
        ),
        'seed': seed,
        'count': len(rows),
        'manifest_sha256': rows_hash(rows),
        'images': rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--val-manifest', type=Path, required=True)
    ap.add_argument('--base-manifest', type=Path, default=BASE_MANIFEST)
    ap.add_argument('--size', type=int, default=SIZE)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    files = [(p, int(n), d) for p, n, d in json.loads(args.val_manifest.read_text())['files']]
    pin = build(json.loads(args.base_manifest.read_text()), files, size=args.size, seed=args.seed)
    args.out.write_text(json.dumps(pin, indent=1, sort_keys=True) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
