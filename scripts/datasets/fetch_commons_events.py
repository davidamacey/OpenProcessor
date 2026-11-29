#!/usr/bin/env python3
"""Fetch licence-filtered event groups from Wikimedia Commons (chapter 10, RQ0 rows 10 and 11).

An event group is the files of one uploader taken on one day (EXIF ``DateTimeOriginal``) inside one set of
categories. ``events`` builds, for each event kind of ``manifests/commons_events_categories.json``, up to
60 groups of 6 or more photos (at most 12 kept per group); ``leak`` builds, for 8 public identities of
``commons_faces_identities.json``, groups of 8 or more photos from the event sub-categories of the identity's
own category. Categories are crawled with ``list=categorymembers`` through a generator that also returns
``imageinfo`` (https://www.mediawiki.org/wiki/API:Categorymembers,
https://www.mediawiki.org/wiki/API:Imageinfo); the licence is ``extmetadata.LicenseShortName``
(https://www.mediawiki.org/wiki/Extension:CommonsMetadata). Only CC0, public domain, CC BY and CC BY-SA are kept.

    fetch_commons_events.py {events,leak} select   --out DIR --cache DIR --manifest PIN.json
    fetch_commons_events.py {events,leak} download --out DIR --manifest PIN.json

``select`` writes the pin (titles, groups, urls); ``download`` fetches exactly the pinned files at the
thumbnail URL Commons returns for a 1024-pixel request and writes their SHA-256 into the pin; a re-run
fetches nothing new and refuses a changed file. Images are never committed; the pin is.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import random
import re
import sys
import time
import urllib.parse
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
    seeded_sample,
    sha256_file,
    write_csv,
    write_json,
)
from scripts.datasets.ch10_sets import group_events
from scripts.datasets.fetch_hires_set import ALLOWED_LICENSE, API_URL, api_get


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_commons_events')

CATEGORIES = Path(__file__).resolve().parent / 'manifests' / 'commons_events_categories.json'
IDENTITIES = Path(__file__).resolve().parent / 'manifests' / 'commons_faces_identities.json'
API_PAUSE_S = 0.8
DOWNLOAD_PAUSE_S = 0.4
DOWNLOAD_THREADS = 3
MIN_SIDE = 1000
MAX_ORIGINAL_BYTES = 60_000_000
INFO_PROPS = 'url|size|mime|user|extmetadata|metadata'
META_FILTER = 'LicenseShortName|Artist'
EXIF_DAY = re.compile(r'(\d{4}):(\d\d):(\d\d) \d\d:\d\d:\d\d')


def exif_day(metadata: list[dict[str, Any]]) -> str | None:
    """``DateTimeOriginal`` ('2012:01:01 19:19:20') as '2012-01-01', or ``None``. The camera's EXIF only:
    the page's 'Taken on' text is typed by the uploader."""
    for m in metadata or []:
        if m.get('name') == 'DateTimeOriginal':
            match = EXIF_DAY.fullmatch(str(m.get('value')).strip())
            if match and match.group(1) != '0000':
                return '-'.join(match.groups())
    return None


def normalise_page(page: dict[str, Any]) -> dict[str, Any] | None:
    """One Commons file as the fields the groups need, or ``None`` when its licence, type, size or EXIF day
    fails: only CC0, public domain, CC BY and CC BY-SA, JPEG, at least ``MIN_SIDE`` pixels on the long side."""
    info = (page.get('imageinfo') or [{}])[0]
    meta = info.get('extmetadata') or {}
    licence = (meta.get('LicenseShortName') or {}).get('value', '')
    if not ALLOWED_LICENSE.match(licence) or info.get('mime') != 'image/jpeg':
        return None
    if (
        max(info.get('width', 0), info.get('height', 0)) < MIN_SIDE
        or info.get('size', 0) > MAX_ORIGINAL_BYTES
    ):
        return None
    day = exif_day(info.get('metadata') or [])
    if day is None or not info.get('user') or not (info.get('thumburl') or info.get('url')):
        return None
    artist = html.unescape(
        re.sub(r'<[^>]+>', '', (meta.get('Artist') or {}).get('value', ''))
    ).strip()
    return {
        'title': page['title'].removeprefix('File:'),
        'user': info['user'],
        'day': day,
        'licence': licence,
        'author': artist or info['user'],
        'url': info.get('thumburl') or info['url'],
        'description_url': info.get('descriptionurl', ''),
    }


def _query(params: dict[str, str]) -> dict[str, Any]:
    time.sleep(API_PAUSE_S)
    return api_get(
        f'{API_URL}?{urllib.parse.urlencode({"action": "query", "format": "json", **params})}'
    )


def list_category(title: str, cache: Path) -> dict[str, Any]:
    """Sub-categories and normalised files of one category (cached on disk, one JSON per category)."""
    path = cache / (hashlib.sha1(title.encode()).hexdigest() + '.json')  # nosec B324  cache key only
    if path.is_file():
        cached: dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
        return cached
    subcats: list[str] = []
    cont: dict[str, str] = {}
    while True:
        r = _query(
            {
                'list': 'categorymembers',
                'cmtitle': f'Category:{title}',
                'cmtype': 'subcat',
                'cmlimit': '500',
                **cont,
            }
        )
        subcats += [m['title'].removeprefix('Category:') for m in r['query']['categorymembers']]
        if 'continue' not in r:
            break
        cont = r['continue']
    files: list[dict[str, Any]] = []
    cont = {}
    pages_seen = 0
    while pages_seen < 10:  # at most 500 files of one category: a bound, not a crawl of all Commons
        r = _query(
            {
                'generator': 'categorymembers',
                'gcmtitle': f'Category:{title}',
                'gcmtype': 'file',
                'gcmlimit': '50',
                'prop': 'imageinfo',
                'iiprop': INFO_PROPS,
                'iiurlwidth': '1024',
                'iiextmetadatafilter': META_FILTER,
                **cont,
            }
        )
        pages_seen += 1
        for page in (r.get('query') or {}).get('pages', {}).values():
            row = normalise_page(page)
            if row is not None:
                files.append(row)
        if 'continue' not in r:
            break
        cont = r['continue']
    out = {
        'category': title,
        'subcats': sorted(subcats),
        'files': sorted(files, key=lambda f: f['title']),
    }
    cache.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    return out


def crawl(
    seeds: list[str], *, max_depth: int, max_categories: int, seed: int, cache: Path
) -> dict[str, list[dict[str, Any]]]:
    """Breadth-first over sub-categories (children in a seeded order), at most ``max_categories`` visited.
    Returns category -> its files."""
    rng = random.Random(seed)
    queue = [(s, 0) for s in seeds]
    seen: set[str] = set()
    out: dict[str, list[dict[str, Any]]] = {}
    while queue and len(seen) < max_categories:
        title, depth = queue.pop(0)
        if title in seen:
            continue
        seen.add(title)
        got = list_category(title, cache)
        out[title] = got['files']
        if depth < max_depth:
            kids = list(got['subcats'])
            rng.shuffle(kids)
            queue += [(k, depth + 1) for k in kids if k not in seen]
    return out


def pick_groups(
    groups: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    max_groups: int,
    max_per_uploader: int,
    max_photos: int,
    seed: int,
) -> list[dict[str, Any]]:
    """A seeded choice of groups (at most ``max_per_uploader`` of one uploader) and of photos in each."""
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    per_user: dict[str, int] = {}
    chosen: list[dict[str, Any]] = []
    for key in keys:
        if len(chosen) >= max_groups:
            break
        if per_user.get(key[0], 0) >= max_per_uploader:
            continue
        per_user[key[0]] = per_user.get(key[0], 0) + 1
        files = seeded_sample(groups[key], max_photos, seed)
        chosen.append(
            {'uploader': key[0], 'day': key[1], 'files': sorted(files, key=lambda f: f['title'])}
        )
    return chosen


def select_events(cfg: dict[str, Any], cache: Path) -> dict[str, Any]:
    taken: set[str] = set()
    kinds: dict[str, Any] = {}
    for kind, seeds in cfg['kinds'].items():
        by_cat = crawl(
            seeds,
            max_depth=cfg['max_depth'],
            max_categories=cfg['max_categories_per_kind'],
            seed=cfg['seed'],
            cache=cache,
        )
        files: dict[str, dict[str, Any]] = {}
        for cat_files in by_cat.values():
            for f in cat_files:
                if f['title'] not in taken:
                    files.setdefault(f['title'], f)
        pool = sorted(files.values(), key=lambda f: f['title'])[: cfg['max_files_per_kind']]
        groups = pick_groups(
            group_events(pool, min_photos=cfg['min_group_photos']),
            max_groups=cfg['max_groups_per_kind'],
            max_per_uploader=cfg['max_groups_per_uploader_per_kind'],
            max_photos=cfg['max_photos_per_group'],
            seed=cfg['seed'],
        )
        for g in groups:
            taken.update(f['title'] for f in g['files'])
        kinds[kind] = {'categories_visited': len(by_cat), 'files_seen': len(pool), 'groups': groups}
        logger.info(
            '%s: %d categories, %d files, %d groups', kind, len(by_cat), len(pool), len(groups)
        )
    return {'schema': 1, 'seed': cfg['seed'], 'kinds': kinds}


def select_leak(cfg: dict[str, Any], cache: Path) -> dict[str, Any]:
    lk = cfg['leak']
    people = json.loads(IDENTITIES.read_text(encoding='utf-8'))
    pool = seeded_sample(
        sorted(people, key=lambda p: p['wikidata_qid']), lk['candidate_pool'], cfg['seed']
    )
    identities: dict[str, Any] = {}
    for person in pool:
        if len(identities) >= lk['identities']:
            break
        by_cat = crawl(
            [person['category']],
            max_depth=lk['person_depth'],
            max_categories=lk['person_max_categories'],
            seed=cfg['seed'],
            cache=cache,
        )
        groups: list[dict[str, Any]] = []
        for cat in sorted(by_cat):
            if cat == person['category']:
                continue  # the person's own category holds portraits, not events
            picked = pick_groups(
                group_events(by_cat[cat], min_photos=lk['min_group_photos']),
                max_groups=99,
                max_per_uploader=99,
                max_photos=lk['max_photos_per_group'],
                seed=cfg['seed'],
            )
            groups.extend({'event_category': cat, **g} for g in picked)
        groups = groups[: lk['max_groups_per_identity']]
        logger.info(
            '%s: %d groups from %d categories', person['identity'], len(groups), len(by_cat)
        )
        if len(groups) >= lk['min_groups_per_identity']:
            identities[person['identity']] = {
                'wikidata_qid': person['wikidata_qid'],
                'category': person['category'],
                'groups': groups,
            }
    return {'schema': 1, 'seed': cfg['seed'], 'identities': identities}


def all_files(pin: dict[str, Any]) -> list[dict[str, Any]]:
    if 'kinds' in pin:
        return [f for k in pin['kinds'].values() for g in k['groups'] for f in g['files']]
    return [f for i in pin['identities'].values() for g in i['groups'] for f in g['files']]


def local_name(f: dict[str, Any]) -> str:
    return hashlib.sha1(f['title'].encode()).hexdigest()[:16] + '.jpg'  # nosec B324  file name only


def fetch_one(f: dict[str, Any], out: Path) -> None:
    time.sleep(DOWNLOAD_PAUSE_S)
    dest = out / local_name(f)
    try:
        download(f['url'], dest, expected_sha256=f.get('sha256'))
    except MissingUpstreamError:
        f['missing'] = True
        return
    f['sha256'] = sha256_file(dest)
    f['file'] = dest.name


def run_download(pin: dict[str, Any], out: Path, manifest: Path) -> None:
    files = all_files(pin)
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as ex:
        list(ex.map(lambda f: fetch_one(f, out), files))
    missing = sum(1 for f in files if f.get('missing'))
    if missing > 0.1 * len(files):
        raise FetchError(f'{missing} of {len(files)} files are gone upstream')
    write_json(manifest, pin)
    write_csv(
        out / 'CREDITS.csv',
        (
            {
                'file': f.get('file', ''),
                'title': f['title'],
                'author': f['author'],
                'licence': f['licence'],
                'source': f['description_url'],
            }
            for f in files
            if not f.get('missing')
        ),
        ['file', 'title', 'author', 'licence', 'source'],
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('set', choices=['events', 'leak'])
    ap.add_argument('step', choices=['select', 'download'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path, default=None)
    ap.add_argument('--manifest', type=Path, required=True)
    a = ap.parse_args()
    cfg = json.loads(CATEGORIES.read_text(encoding='utf-8'))
    if a.step == 'select':
        if a.manifest.is_file():
            logger.info('pin %s exists, nothing to select', a.manifest)
            return 0
        cache = a.cache or a.out / '_cache'
        pin = select_events(cfg, cache) if a.set == 'events' else select_leak(cfg, cache)
        write_json(a.manifest, pin)
        return 0
    pin = json.loads(a.manifest.read_text(encoding='utf-8'))
    run_download(pin, a.out, a.manifest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
