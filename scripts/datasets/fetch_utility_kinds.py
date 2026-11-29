#!/usr/bin/env python3
"""Fetch the public sets that judge the utility kinds (screenshot, receipt, document, whiteboard, slide).

Three sets, each with a pin under ``manifests/``:

``openimages``  Open Images V7 image-level labels ``Whiteboard``, ``Screenshot``, ``Presentation``,
    ``Document``, ``Receipt`` and the negatives ``Television``, ``Computer monitor``, ``Poster``,
    ``Arcade game``: at most 1,500 photos per label, seeded, human-verified positives only
    (``oidv7-*-annotations-human-imagelabels.csv`` with ``Confidence`` 1). Labels CC BY 4.0, pictures
    CC BY 2.0 (https://storage.googleapis.com/openimages/web/index.html). The validation and test splits come
    first; the train labels (streamed, never stored) are read only for a label that is short of 1,500.
``rico``  1,000 UI screenshots sampled from the Voxel51 copy of RICO at a pinned revision (CC BY 4.0 as its
    card states; numbers only).
``lpm``  500 lecture slides sampled from the LPM dataset zip (CC BY-NC-SA 4.0; numbers only).

    fetch_utility_kinds.py {openimages,rico,lpm} --out DIR --manifest PIN.json [--work DIR]

A re-run fetches nothing that is on disk and refuses a file whose SHA-256 differs from the pin.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import (
    USER_AGENT,
    FetchError,
    download,
    seeded_sample,
    sha256_file,
    write_json,
)


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_utility_kinds')

SEED = 10
OI = 'https://storage.googleapis.com/openimages'
CLASS_DESCRIPTIONS = f'{OI}/v7/oidv7-class-descriptions.csv'
LABEL_FILES = {
    s: f'{OI}/v7/oidv7-{s}-annotations-human-imagelabels.csv' for s in ('val', 'test', 'train')
}
IMAGE_FILES = {
    'val': f'{OI}/2018_04/validation/validation-images-with-rotation.csv',
    'test': f'{OI}/2018_04/test/test-images-with-rotation.csv',
    'train': f'{OI}/2018_04/train/train-images-boxable-with-rotation.csv',
}
OI_SPLIT_DIR = {'val': 'validation', 'test': 'test', 'train': 'train'}
IMAGE_URL = 'https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg'
PICTURE_LICENCE = 'https://creativecommons.org/licenses/by/2.0/'
LABELS = (
    'Whiteboard',
    'Screenshot',
    'Presentation',
    'Document',
    'Receipt',
    'Television',
    'Computer monitor',
    'Poster',
    'Arcade game',
)
PER_LABEL = 1500
RICO_REPO = 'Voxel51/rico'
RICO_REVISION = 'a675f84fbb93e23e1a74681638951c8efe18c0eb'
RICO_N = 1000
LPM_URL = 'https://drive.usercontent.google.com/download?id=1yoilKif2bBb8Z9j8D5yqQKmjzG0uS7IB&export=download&confirm=t'
LPM_N = 500
THREADS = 4


def stream_csv(url: str) -> Any:
    """Rows of a remote CSV as dicts, read as a stream (nothing is stored)."""
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    resp = urllib.request.urlopen(req, timeout=120)  # nosec B310  fixed public https host
    return csv.DictReader(io.TextIOWrapper(resp, encoding='utf-8', newline=''))


def positives(split: str, label_ids: dict[str, str]) -> dict[str, set[str]]:
    """label -> image ids whose human-verified label is positive (``Confidence`` 1) in ``split``."""
    by_id = {v: k for k, v in label_ids.items()}
    out: dict[str, set[str]] = {k: set() for k in label_ids}
    for row in stream_csv(LABEL_FILES[split]):
        name = by_id.get(row['LabelName'])
        if name is not None and float(row['Confidence']) == 1.0:
            out[name].add(row['ImageID'])
    return out


def image_rows(split: str, wanted: set[str]) -> dict[str, dict[str, str]]:
    """The images-CSV rows of ``wanted`` ids whose picture licence is CC BY 2.0."""
    return {
        r['ImageID']: r
        for r in stream_csv(IMAGE_FILES[split])
        if r['ImageID'] in wanted and r['License'] == PICTURE_LICENCE
    }


def select_openimages(work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    desc = download(CLASS_DESCRIPTIONS, work / 'oidv7-class-descriptions.csv')
    with desc.open(encoding='utf-8', newline='') as f:
        names = {r[1]: r[0] for r in csv.reader(f)}
    label_ids = {n: names[n] for n in LABELS}
    pool: dict[str, list[tuple[str, str]]] = {n: [] for n in LABELS}
    info: dict[tuple[str, str], dict[str, str]] = {}
    for split in ('val', 'test', 'train'):
        short = [n for n in LABELS if len({i for s, i in pool[n]}) < PER_LABEL]
        if split == 'train' and not short:
            break
        pos = positives(split, {n: label_ids[n] for n in (short if split == 'train' else LABELS)})
        rows = image_rows(split, set().union(*pos.values()))
        for name, ids in pos.items():
            pool[name] += [(split, i) for i in sorted(ids) if i in rows]
        info.update({(split, i): r for i, r in rows.items()})
        logger.info('%s: %s', split, {n: len(v) for n, v in pool.items()})
    labels: dict[str, Any] = {}
    for name in LABELS:
        chosen = seeded_sample(sorted(pool[name]), PER_LABEL, SEED)
        labels[name] = {
            'label_id': label_ids[name],
            'available': len(pool[name]),
            'images': sorted(chosen),
        }
    photos: dict[str, Any] = {}
    for name, entry in labels.items():
        for split, i in entry['images']:
            r = info[(split, i)]
            photos.setdefault(
                i,
                {
                    'image_id': i,
                    'split': split,
                    'author': r['Author'],
                    'title': r['Title'],
                    'source': r['OriginalLandingURL'],
                    'labels': [],
                },
            )['labels'].append(name)
        entry['images'] = [i for _, i in entry['images']]
    return {
        'schema': 1,
        'seed': SEED,
        'labels': labels,
        'photos': [photos[k] for k in sorted(photos)],
    }


def download_openimages(pin: dict[str, Any], out: Path) -> None:
    def one(p: dict[str, Any]) -> None:
        dest = out / 'images' / f'{p["image_id"]}.jpg'
        download(
            IMAGE_URL.format(split=OI_SPLIT_DIR[p['split']], image_id=p['image_id']),
            dest,
            expected_sha256=p.get('sha256'),
        )
        p['sha256'] = sha256_file(dest)

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(one, pin['photos']))


def select_rico(work: Path) -> dict[str, Any]:
    listing = download(
        f'https://huggingface.co/api/datasets/{RICO_REPO}/revision/{RICO_REVISION}',
        work / 'rico_listing.json',
    )
    siblings = json.loads(listing.read_text(encoding='utf-8'))['siblings']
    paths = sorted(s['rfilename'] for s in siblings if s['rfilename'].endswith('.jpg'))
    return {
        'schema': 1,
        'seed': SEED,
        'revision': RICO_REVISION,
        'available': len(paths),
        'photos': [{'path': p} for p in seeded_sample(paths, RICO_N, SEED)],
    }


def download_rico(pin: dict[str, Any], out: Path) -> None:
    def one(p: dict[str, Any]) -> None:
        name = p['path'].replace('/', '_')
        dest = out / 'images' / name
        download(
            f'https://huggingface.co/datasets/{RICO_REPO}/resolve/{RICO_REVISION}/{p["path"]}',
            dest,
            expected_sha256=p.get('sha256'),
        )
        p['sha256'] = sha256_file(dest)
        p['file'] = name

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(one, pin['photos']))


def slide_members(zf: zipfile.ZipFile) -> list[str]:
    return sorted(
        n
        for n in zf.namelist()
        if Path(n).name.startswith('slide_') and n.endswith('.jpg') and '_ocr' not in n
    )


def run_lpm(out: Path, work: Path, pin: dict[str, Any] | None) -> dict[str, Any]:
    zpath = download(LPM_URL, work / 'lpmdata.zip', max_bytes=2_000_000_000)
    with zipfile.ZipFile(zpath) as zf:
        members = slide_members(zf)
        chosen = (
            [p['member'] for p in pin['photos']] if pin else seeded_sample(members, LPM_N, SEED)
        )
        photos = []
        for m in chosen:
            name = m.replace('/', '_')
            dest = out / 'images' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_file():
                dest.write_bytes(zf.read(m))
            photos.append({'member': m, 'file': name, 'sha256': sha256_file(dest)})
    return {'schema': 1, 'seed': SEED, 'available': len(members), 'photos': photos}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('set', choices=['openimages', 'rico', 'lpm'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    a = ap.parse_args()
    pin = json.loads(a.manifest.read_text(encoding='utf-8')) if a.manifest.is_file() else None
    if a.set == 'lpm':
        write_json(a.manifest, run_lpm(a.out, a.work, pin))
        return 0
    if pin is None:
        pin = select_openimages(a.work) if a.set == 'openimages' else select_rico(a.work)
        write_json(a.manifest, pin)
    (download_openimages if a.set == 'openimages' else download_rico)(pin, a.out)
    if not all(p.get('sha256') for p in pin['photos']):
        raise FetchError('a photo has no hash after the download')
    write_json(a.manifest, pin)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
