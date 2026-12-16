#!/usr/bin/env python3
"""The two checks of the two-host run (scripts/test/two_host_s3.sh) that need Python.

    two_host_s3_checks.py ingest   --api URL --container-dir DIR --data-dir DIR [--count N] [--project SLUG]
    two_host_s3_checks.py originals                                  # runs INSIDE a container of host B

``ingest`` posts the first N photos of ``<data-dir>/train/images`` (what ``make sample-coco-cars-train`` wrote) to the
API of host A as one ingest batch. ``originals`` reads every original in the bucket through the product's own S3
store (``OP_STORAGE_URL`` and the key files of the container) and compares each object's SHA-256 with its key (an
original's key ends in its own SHA-256); it exits 1 on the first object that differs and prints the count it checked.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


ORIGINALS_MARKER = '/originals/'
BATCH_SOURCE = 'two_host_s3'
TIMEOUT_S = 60


def _ingest(args: argparse.Namespace) -> int:
    import requests

    from scripts.lib import api_auth

    names = sorted(p.name for p in (args.data_dir / 'train' / 'images').glob('*.jpg'))[: args.count]
    if len(names) < args.count:
        print(f'only {len(names)} photos under {args.data_dir}/train/images', file=sys.stderr)
        return 1
    session = requests.Session()
    session.headers.update(api_auth.headers_for(args.api, args))
    base = f'{args.api}{args.api_prefix}'
    session.post(  # 409 when the project exists
        f'{base}/projects',
        json={'slug': args.project, 'display_name': args.project},
        timeout=TIMEOUT_S,
    )
    items = [
        {'path': f'{args.container_dir}/train/images/{name}', 'source': BATCH_SOURCE}
        for name in names
    ]
    done = session.post(
        f'{base}/projects/{args.project}/ingest/batch', json={'items': items}, timeout=TIMEOUT_S
    )
    if not done.ok:
        print(f'ingest answered {done.status_code}: {done.text[:300]}', file=sys.stderr)
        return 1
    print(f'ingested {len(items)} photos into {args.project}')
    return 0


def _originals() -> int:
    from src.clients.storage.s3 import s3_store
    from src.config.storage import store_s3_settings

    store = s3_store(store_s3_settings())
    checked = 0
    for key in store.list_prefix('projects/'):
        if ORIGINALS_MARKER not in key:
            continue
        digest = hashlib.sha256()
        with store.open_read(key) as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != key.rsplit('/', 1)[-1]:
            print(f'DIFFERS {key}', file=sys.stderr)
            return 1
        checked += 1
    print(f'{checked} originals read from the bucket, every SHA-256 equals its key')
    return 0 if checked else 1


def main(argv: list[str] | None = None) -> int:
    from scripts.lib import api_auth

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ingest = sub.add_parser('ingest')
    ingest.add_argument('--api', default='http://localhost:4703')
    ingest.add_argument('--api-prefix', default='/curation')
    ingest.add_argument('--project', default='two-host')
    ingest.add_argument('--container-dir', required=True)
    ingest.add_argument('--data-dir', type=Path, required=True)
    ingest.add_argument('--count', type=int, default=20)
    api_auth.add_api_key_argument(ingest)
    sub.add_parser('originals')
    args = parser.parse_args(argv)
    return _ingest(args) if args.command == 'ingest' else _originals()


if __name__ == '__main__':
    sys.exit(main())
