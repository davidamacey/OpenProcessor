#!/usr/bin/env python3
"""Fetch DogFaceNet (8,363 aligned dog faces of 1,393 dogs) for the pet re-identification check (RQ3).

Source: Zenodo record https://zenodo.org/records/12578449 (stated licence CC BY 4.0; code MIT at
https://github.com/GuillaumeMougeot/DogFaceNet). The repository README says the pictures were retrieved from
the web, so the picture terms are unclear whatever Zenodo says: the set gives numbers only, never a shipped
weight or threshold. The fetcher takes ``DogFaceNet_224resized.zip`` (75 MB) and checks the MD5 Zenodo lists.

Dogs-World (Kaggle ``lextoumbourou/dogs-world``, 73.8 GB, CC0) and Cat Individual Images (Kaggle
``timost1234/cat-individuals``, 11.2 GB, CC BY 4.0) are Kaggle downloads that need the owner's Kaggle login;
they are not fetched here.

    fetch_pet_reid.py --out DIR --manifest scripts/datasets/manifests/dogfacenet.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import zipfile
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import FetchError, download, sha256_file, write_json


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_pet_reid')

RECORD = 'https://zenodo.org/api/records/12578449/files'
ZIP_NAME = 'DogFaceNet_224resized.zip'
ZIP_MD5 = '010c207e202bb499039452aa7363b015'


def md5_file(path: Path) -> str:
    h = hashlib.md5()  # nosec B324  the checksum Zenodo publishes
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_members(zf: zipfile.ZipFile) -> list[str]:
    names = [n for n in zf.namelist() if not n.endswith('/')]
    bad = [n for n in names if n.startswith('/') or '..' in Path(n).parts]
    if bad:
        raise FetchError(f'refusing archive member {bad[0]!r}')
    return sorted(names)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    a = ap.parse_args()
    zpath = download(f'{RECORD}/{ZIP_NAME}/content', a.out / '_archive' / ZIP_NAME)
    if md5_file(zpath) != ZIP_MD5:
        raise FetchError(f'{ZIP_NAME}: MD5 differs from the Zenodo record')
    with zipfile.ZipFile(zpath) as zf:
        names = safe_members(zf)
        pin = json.loads(a.manifest.read_text(encoding='utf-8')) if a.manifest.is_file() else {}
        files = []
        for n in names:
            dest = a.out / 'images' / n
            if not dest.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(n))
            files.append([n, sha256_file(dest)])
    if pin and pin.get('files') != files:
        raise FetchError('the extracted files differ from the pin')
    write_json(
        a.manifest,
        {
            'schema': 1,
            'archive': ZIP_NAME,
            'archive_md5': ZIP_MD5,
            'archive_sha256': sha256_file(zpath),
            'files': files,
        },
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
