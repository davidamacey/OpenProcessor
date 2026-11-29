#!/usr/bin/env python3
"""Fetch Crossmodal-3600 (XM3600): 3,600 Open Images photos with captions in 36 languages.

Sources (https://google.github.io/crossmodal-3600/, paper https://arxiv.org/abs/2205.12522): the captions
(its captions zip, CC BY 4.0) and its image-attributions CSV (per photo author, title and
licence; every row is CC BY 2.0). A photo comes from the Open Images mirror
(``https://s3.amazonaws.com/open-images-dataset/<split>/<id>.jpg``, validation and test splits), else from the
Flickr original named in the attribution file (its ``OriginalMD5`` is checked), else from the 640-pixel
Flickr copy; the pin records which source each photo came from.

    fetch_xm3600.py --out DIR --manifest PIN.json

A re-run fetches nothing that is on disk and refuses a file whose SHA-256 differs from the pin.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import (
    FetchError,
    MissingUpstreamError,
    download,
    sha256_file,
    write_json,
)


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_xm3600')

BASE = 'https://google.github.io/crossmodal-3600/web-data'
OI_MIRROR = 'https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg'
LICENCE_URL = 'https://creativecommons.org/licenses/by/2.0/'
PAUSE_S = 0.2
FLICKR_PAUSE_S = 1.5
THREADS = 4


def md5_b64(path: Path) -> str:
    return base64.b64encode(hashlib.md5(path.read_bytes()).digest()).decode()  # nosec B324  upstream checksum


def fetch_photo(row: dict[str, str], images: Path) -> dict[str, Any]:
    image_id = row['ImageID']
    dest = images / f'{image_id}.jpg'
    time.sleep(PAUSE_S)
    candidates: list[tuple[str, str]] = []
    if row['Subset'] in {'validation', 'test'}:
        candidates.append(
            ('open_images_mirror', OI_MIRROR.format(split=row['Subset'], image_id=image_id))
        )
    candidates += [('flickr_original', row['OriginalURL']), ('flickr_640', row['Thumbnail300KURL'])]
    for source, url in candidates:
        if not url.startswith('https://'):
            continue
        if source.startswith('flickr'):
            time.sleep(FLICKR_PAUSE_S)  # Flickr answers 429 to a fast client
        try:
            download(url, dest, retries=2)
        except (MissingUpstreamError, FetchError):
            continue
        if source == 'flickr_original' and md5_b64(dest) != row['OriginalMD5']:
            dest.unlink()
            continue
        return {
            'image_id': image_id,
            'source': source,
            'sha256': sha256_file(dest),
            'subset': row['Subset'],
            'rotation': row['Rotation'],
        }
    return {
        'image_id': image_id,
        'source': 'missing',
        'sha256': '',
        'subset': row['Subset'],
        'rotation': row['Rotation'],
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    download(f'{BASE}/captions.zip', a.out / 'captions.zip')
    attr = download(f'{BASE}/image_attributions.csv', a.out / 'image_attributions.csv')
    with attr.open(encoding='utf-8', newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r['ImageID'])
    bad = [r['ImageID'] for r in rows if r['License'] != LICENCE_URL]
    if bad:
        raise FetchError(f'{len(bad)} photos are not CC BY 2.0, e.g. {bad[0]}')
    with ThreadPoolExecutor(THREADS) as ex:
        results = list(ex.map(lambda r: fetch_photo(r, a.out / 'images'), rows))
    missing = [r['image_id'] for r in results if r['source'] == 'missing']
    if missing:
        logger.warning('%d photos could not be fetched', len(missing))
    write_json(
        a.manifest, {'schema': 1, 'count': len(results), 'missing': missing, 'photos': results}
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
