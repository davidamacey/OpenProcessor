#!/usr/bin/env python3
"""Fetch the two small look-up sets of chapter 10 (RQ12): a Pl@ntNet-300K subset and Google Landmarks v2.

``plantnet``  20 species with at least 50 train photos, 10 photos each (200), from the Zenodo record
    https://zenodo.org/records/4726653 (CC BY 4.0). The 31.7 GB archive is not downloaded: ``remotezip``
    (https://github.com/gtsystem/python-remotezip, MIT) reads the zip's central directory and the chosen
    members by HTTP range (Zenodo answers ``Accept-Ranges: bytes``). Needs ``remotezip``, so run it with the
    research venv (a venv with ``remotezip`` and Pillow).
``landmarks``  20 landmarks, up to 5 photos each, from https://github.com/cvdfoundation/google-landmark
    (labels CC BY 4.0). ``train_attribution.csv`` gives each photo's author and licence; only CC0, public
    domain, CC BY and CC BY-SA photos are kept, and the picture comes from Wikimedia Commons at the thumbnail
    URL its API returns for a 1024-pixel request.

    fetch_lookup_sets.py {plantnet,landmarks} --out DIR --manifest PIN.json

A re-run fetches nothing that is on disk and refuses a file whose SHA-256 differs from the pin.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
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
from scripts.datasets.fetch_hires_set import API_URL, api_get


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_lookup_sets')

SEED = 10
PLANTNET_URL = 'https://zenodo.org/api/records/4726653/files/plantnet_300K.zip/content'
PLANTNET_SPECIES, PLANTNET_MIN_TRAIN, PLANTNET_PER_SPECIES = 20, 50, 10
GLD_META = 'https://s3.amazonaws.com/google-landmark/metadata'
GLD_LANDMARKS, GLD_PER_LANDMARK, GLD_MIN_IMAGES, GLD_CANDIDATES, GLD_PROBE = 20, 5, 30, 80, 15
#: GLDv2 licence strings look like 'CC BY-SA 3.0(http://...)' or 'GFDL(...)/CC-BY-SA-3.0(...)'.
GLD_ALLOWED = re.compile(r'(CC0|public domain|CC[ -]BY(?![ -]N[CD]))', re.IGNORECASE)
GLD_FORBIDDEN = re.compile(r'CC[ -]BY[-A-Z]*[ -]N[CD]', re.IGNORECASE)
PAUSE_S = 0.8


def licence_allowed(licence: str) -> bool:
    """A GLDv2 licence string that names CC0, public domain, CC BY or CC BY-SA and no NC or ND clause."""
    return bool(GLD_ALLOWED.search(licence)) and not GLD_FORBIDDEN.search(licence)


def pick_species(members: list[str], seed: int) -> dict[str, list[str]]:
    """species id -> chosen train members, from a zip's member names: ``PLANTNET_SPECIES`` species with
    at least ``PLANTNET_MIN_TRAIN`` train photos, ``PLANTNET_PER_SPECIES`` photos each, both seeded."""
    by_species: dict[str, list[str]] = defaultdict(list)
    for m in members:
        parts = m.split('/')
        if len(parts) == 4 and parts[1] == 'images_train' and parts[3].endswith('.jpg'):
            by_species[parts[2]].append(m)
    eligible = sorted(s for s, v in by_species.items() if len(v) >= PLANTNET_MIN_TRAIN)
    chosen = seeded_sample(eligible, PLANTNET_SPECIES, seed)
    return {
        s: sorted(seeded_sample(sorted(by_species[s]), PLANTNET_PER_SPECIES, seed))
        for s in sorted(chosen)
    }


def run_plantnet(out: Path, pin: dict[str, Any] | None) -> dict[str, Any]:
    from remotezip import RemoteZip

    z = RemoteZip(PLANTNET_URL, headers={'User-Agent': USER_AGENT})
    meta = json.loads(z.read('plantnet_300K/plantnet300K_metadata.json'))
    names = json.loads(z.read('plantnet_300K/plantnet300K_species_names.json'))
    picked = (
        {
            p['species_id']: [
                x['member'] for x in pin['photos'] if x['species_id'] == p['species_id']
            ]
            for p in pin['photos']
        }
        if pin
        else pick_species(z.namelist(), SEED)
    )
    photos = []
    for species, members in picked.items():
        for m in members:
            dest = out / 'images' / species / Path(m).name
            if not dest.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(m))
            row = meta.get(Path(m).stem, {})
            photos.append(
                {
                    'member': m,
                    'species_id': species,
                    'species': names.get(species, ''),
                    'licence': row.get('license', ''),
                    'author': row.get('author', ''),
                    'sha256': sha256_file(dest),
                }
            )
    return {'schema': 1, 'seed': SEED, 'source': 'zenodo_4726653_remotezip', 'photos': photos}


def stream_rows(url: str) -> Any:
    resp = urllib.request.urlopen(
        urllib.request.Request(url, headers={'User-Agent': USER_AGENT}), timeout=300
    )  # nosec B310  fixed public https host
    return csv.reader(io.TextIOWrapper(resp, encoding='utf-8', newline=''))


def thumb_urls(titles: list[str]) -> dict[str, str]:
    """Commons file title -> thumbnail URL for a 1024-pixel request."""
    out: dict[str, str] = {}
    for i in range(0, len(titles), 40):
        time.sleep(PAUSE_S)
        q = urllib.parse.urlencode(
            {
                'action': 'query',
                'format': 'json',
                'titles': '|'.join(titles[i : i + 40]),
                'prop': 'imageinfo',
                'iiprop': 'url',
                'iiurlwidth': '1024',
            }
        )
        for page in (api_get(f'{API_URL}?{q}').get('query') or {}).get('pages', {}).values():
            info = (page.get('imageinfo') or [{}])[0]
            if info.get('thumburl') or info.get('url'):
                out[page['title']] = info.get('thumburl') or info['url']
    return out


def select_landmarks(work: Path) -> dict[str, Any]:
    clean = download(f'{GLD_META}/train_clean.csv', work / 'train_clean.csv')
    categories = download(
        f'{GLD_META}/train_label_to_category.csv', work / 'train_label_to_category.csv'
    )
    with clean.open(encoding='utf-8', newline='') as f:
        images = {int(r[0]): r[1].split() for r in list(csv.reader(f))[1:]}
    with categories.open(encoding='utf-8', newline='') as f:
        category = {int(r[0]): r[1] for r in list(csv.reader(f))[1:]}
    eligible = sorted(k for k, v in images.items() if len(v) >= GLD_MIN_IMAGES)
    cand = {
        k: seeded_sample(sorted(images[k]), GLD_PROBE, SEED)
        for k in seeded_sample(eligible, GLD_CANDIDATES, SEED)
    }
    wanted = {i for ids in cand.values() for i in ids}
    rows: dict[str, dict[str, str]] = {}
    for r in stream_rows(f'{GLD_META}/train_attribution.csv'):
        if r[0] in wanted:
            rows[r[0]] = {'id': r[0], 'url': r[1], 'author': r[2], 'licence': r[3], 'title': r[4]}
    landmarks = []
    for k in sorted(cand):
        ok = [
            rows[i]
            for i in sorted(cand[k])
            if i in rows
            and licence_allowed(rows[i]['licence'])
            and rows[i]['title'].lower().endswith(('.jpg', '.jpeg'))
        ]
        if len(ok) >= GLD_PER_LANDMARK:
            landmarks.append(
                {'landmark_id': k, 'category': category.get(k, ''), 'photos': ok[:GLD_PER_LANDMARK]}
            )
    landmarks = landmarks[:GLD_LANDMARKS]
    urls = thumb_urls([p['title'] for lm in landmarks for p in lm['photos']])
    for lm in landmarks:
        lm['photos'] = [
            {**p, 'download_url': urls[p['title']]} for p in lm['photos'] if p['title'] in urls
        ]
    return {
        'schema': 1,
        'seed': SEED,
        'landmarks': [lm for lm in landmarks if len(lm['photos']) >= GLD_PER_LANDMARK],
    }


def run_landmarks(out: Path, work: Path, pin: dict[str, Any] | None) -> dict[str, Any]:
    pin = pin or select_landmarks(work)
    for lm in pin['landmarks']:
        for p in lm['photos']:
            time.sleep(PAUSE_S)
            dest = out / 'images' / str(lm['landmark_id']) / f'{p["id"]}.jpg'
            download(p['download_url'], dest, expected_sha256=p.get('sha256'))
            p['sha256'] = sha256_file(dest)
    return pin


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('set', choices=['plantnet', 'landmarks'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    a = ap.parse_args()
    pin = json.loads(a.manifest.read_text(encoding='utf-8')) if a.manifest.is_file() else None
    result = run_plantnet(a.out, pin) if a.set == 'plantnet' else run_landmarks(a.out, a.work, pin)
    if not (result.get('photos') or result.get('landmarks')):
        raise FetchError('nothing was selected')
    write_json(a.manifest, result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
