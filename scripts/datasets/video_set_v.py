#!/usr/bin/env python3
"""Video set V: one public video set, pinned by a manifest, for every research run and gate row of chapter 14.

Real people, speech, text, HDR, phone-like encodes, Live and motion photos, crafted bad files and judged
truth. Nothing private; every file carries its source, licence, author and SHA-256 in
``manifests/video_set_v.json``. Only CC0, public domain, CC BY, CC BY-SA (and the repository licence of the
GoPro samples, never used for truth) pass the allow-list; NC and ND are refused by name.

    video_set_v.py --fetch [--plan-only] [--data-root DIR] [--max-bytes 30G]
    video_set_v.py --sample-to DIR [--sample-max-bytes 5G]
    video_set_v.py --derive [--ffmpeg /opt/ffmpeg/ffmpeg] [--jobs 2]
    video_set_v.py --truth-prepare | --truth-collect
    video_set_v.py --verify

Heavy steps (fetch, derive, truth-prepare) are run by the coordinator, never by a lane. ``--fetch`` prints the
planned total and refuses a plan above ``--max-bytes`` before it downloads anything. The data folder is named by the caller
(``--data-root`` or ``$VIDEO_SET_V_ROOT``: the coordinator puts it on the NAS bench area because the NVMe disk is
too full; no host path is written in the tree);
``--sample-to`` copies a small decode-timing sample of at most ``--sample-max-bytes`` (default 5 GB, a fixed
list of the manifest) to a local disk for timing runs. Derives use the
jellyfin-ffmpeg of the product (``/opt/ffmpeg/ffmpeg`` in the media image), whose ``-version`` line is
recorded in the manifest.

Documentation read for this script:
- Commons ``prop=imageinfo`` (``iiprop`` ``url|size|mime|user|sha1|extmetadata|metadata``, ``iiextmetadatafilter``;
  https://www.mediawiki.org/wiki/API:Imageinfo) and the licence fields of CommonsMetadata
  (https://www.mediawiki.org/wiki/Extension:CommonsMetadata);
- ffmpeg ``drawtext`` (``textfile`` avoids the escaping layers, ``enable`` is the timeline option;
  https://ffmpeg.org/ffmpeg-filters.html#drawtext-1), ``-display_rotation`` (an input option that sets the
  display matrix, https://ffmpeg.org/ffmpeg.html) and the ``mov_text`` encoder (``ffmpeg -h encoder=mov_text``);
- Android Motion Photo format 1.0 (https://developer.android.com/media/platform/motion-photo-format);
- ExifTool tag pages: QuickTime ``Keys:ContentIdentifier`` (https://exiftool.org/TagNames/QuickTime.html) and
  Apple maker note 0x0011 ``ContentIdentifier`` (https://exiftool.org/TagNames/Apple.html).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import re
import shutil
import subprocess  # nosec B404  fixed argument lists, no shell
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, get_args


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_sets_ch9 import ExifToolSession, Source as MotionSource, WorkTree
from scripts.bench._eval_sets_media import CRAFTED, MOTION_GOOD, make_motion, write_motion_photo
from scripts.datasets import proxy_commons
from scripts.datasets._common import (
    USER_AGENT,
    FetchError,
    MissingUpstreamError,
    download,
    seeded_sample,
    sha256_file,
    write_json,
)
from scripts.datasets.fetch_hires_set import API_URL, api_get
from src.domain.motion_photo import REFUSAL_CODES
from src.schemas.curation.library_video_analysis import VideoRefusal


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('video_set_v')

SCHEMA: Final = 1
DATA_ROOT_ENV: Final = 'VIDEO_SET_V_ROOT'
EXISTING_ROOT_ENV: Final = 'VIDEO_SET_V_EXISTING_ROOT'
DEFAULT_MAX_BYTES: Final = 30 * 1024**3
DEFAULT_FFMPEG: Final = '/opt/ffmpeg/ffmpeg'
MANIFEST_PATH: Final = Path(__file__).resolve().parent / 'manifests' / 'video_set_v.json'
SEED: Final = 14
SIZE_SLACK: Final = 1 << 20
MAX_CLIP_BYTES: Final = 250 * 1024**2
CLIP_MIN_S: Final = 10.0
CLIP_MAX_S: Final = 120.0
MIN_COMMONS_CLIPS: Final = 150
COMMONS_CLIPS: Final = 160
COMMONS_PAUSE_S: Final = 0.5
COMMONS_VIDEO_MIMES: Final = frozenset({'video/webm', 'video/ogg', 'application/ogg', 'video/mp4'})
PROBE_TIMEOUT_S: Final = 60
EXIFTOOL_TIMEOUT_S: Final = 60

VIDEO_REFUSALS: Final[tuple[str, ...]] = get_args(VideoRefusal)
MOTION_REFUSALS: Final[tuple[str, ...]] = tuple(sorted(REFUSAL_CODES))
KINDS: Final = frozenset(
    {
        'source', 'still', 'subtitle', 'audio', 'sidecar', 'derived', 'video_crafted', 'motion',
        'motion_crafted', 'live_still', 'live_clip', 'track',
    }
)  # fmt: skip
REQUIRED_KEYS: Final = frozenset(
    {
        'id', 'path', 'kind', 'source_id', 'source_url', 'licence', 'licence_basis', 'author', 'sha256',
        'size', 'truth_ok', 'facts',
    }
)  # fmt: skip
VIDEO_FACT_KEYS: Final = ('video_codec', 'width', 'height', 'duration_s')
VIDEO_KINDS: Final = frozenset({'source', 'derived', 'live_clip'})


# --- licences -----------------------------------------------------------------------------------------------


class LicenceRefusedError(FetchError):
    """A file whose licence is not on the allow-list (NC, ND and anything unknown)."""


_REFUSED = re.compile(
    r'(?:-|\b)(NC|ND)\b|non-?commercial|no[ -]?derivativ|GFDL|fair use', re.IGNORECASE
)
_CC_BY = re.compile(
    r'^CC[ -]BY(-SA)?[ -](\d\.\d)(?:[ -](?:[A-Za-z]{2,3}|generic|unported|international))?$',
    re.IGNORECASE,
)
_CC0 = re.compile(r'^CC0(?:[ -]1\.0)?(?: universal)?$', re.IGNORECASE)
_PD = re.compile(r'^(?:public domain|PD)\b', re.IGNORECASE)
_ALLOWED_ID = re.compile(r'^(?:CC0-1\.0|PD|CC-BY(?:-SA)?-\d\.\d|Apache-2\.0)$')


def licence_id(text: str) -> str:
    """The canonical id of a Commons ``LicenseShortName`` or a page's licence text, or a refusal."""
    plain = html.unescape(text).strip()
    if _REFUSED.search(plain):
        raise LicenceRefusedError(f'licence {plain!r} is non-commercial or no-derivatives: refused')
    if _CC0.match(plain):
        return 'CC0-1.0'
    if _PD.match(plain):
        return 'PD'
    match = _CC_BY.match(plain)
    if match is None:
        raise LicenceRefusedError(f'licence {plain!r} is not on the allow-list')
    return f'CC-BY{"-SA" if match.group(1) else ""}-{match.group(2)}'


def is_allowed_licence(identifier: str) -> bool:
    return _ALLOWED_ID.match(identifier) is not None


@dataclass(frozen=True)
class Source:
    """A place files come from; ``basis`` says where the licence was read (``repo`` never carries truth)."""

    id: str
    name: str
    page: str
    licence: str
    author: str
    basis: str = 'page'
    truth_ok: bool = True


SOURCES: Final[dict[str, Source]] = {
    s.id: s
    for s in (
        Source('tos', 'Tears of Steel', 'https://mango.blender.org/download/', 'CC-BY-3.0',
               '(CC) Blender Foundation | mango.blender.org'),
        Source('sintel', 'Sintel', 'https://durian.blender.org/download/', 'CC-BY-3.0',
               '(CC) Blender Foundation | durian.blender.org'),
        Source('netflix', 'Netflix Open Content', 'https://opencontent.netflix.com/', 'CC-BY-4.0',
               'Netflix, Inc.'),
        Source('jellyfin', 'Jellyfin test videos', 'https://repo.jellyfin.org/test-videos/', 'CC-BY-SA-4.0',
               'Gnattu (Jellyfin test videos)'),
        Source('gopro', 'GoPro gpmf-parser samples', 'https://github.com/gopro/gpmf-parser', 'Apache-2.0',
               'GoPro', basis='repo', truth_ok=False),
        Source('commons', 'Wikimedia Commons', 'https://commons.wikimedia.org/', 'CC-BY-SA-4.0',
               'per file', basis='api'),
        Source('librispeech', 'LibriSpeech test-clean', 'https://www.openslr.org/12/', 'CC-BY-4.0',
               'Vassil Panayotov et al. (LibriSpeech)'),
        Source('crafted', 'generated test files', 'scripts/datasets/video_set_v.py', 'CC0-1.0',
               'OpenProcessor contributors (generated with ffmpeg lavfi)'),
    )
}  # fmt: skip


# --- manifest -----------------------------------------------------------------------------------------------

_SHA256 = re.compile(r'^[0-9a-f]{64}$')


def safe_relpath(rel: str) -> bool:
    path = Path(rel)
    return bool(rel) and not path.is_absolute() and '..' not in path.parts


def _entry_errors(entry: dict[str, Any], ids: set[str]) -> list[str]:
    name = entry.get('id', '?')
    errors = [f'{name}: missing {k}' for k in sorted(REQUIRED_KEYS - set(entry))]
    if errors:
        return errors
    if entry['kind'] not in KINDS:
        errors.append(f'{name}: unknown kind {entry["kind"]!r}')
    if not safe_relpath(entry['path']):
        errors.append(f'{name}: unsafe path {entry["path"]!r}')
    if not _SHA256.match(str(entry['sha256'])):
        errors.append(f'{name}: sha256 is not 64 hex digits')
    if not isinstance(entry['size'], int) or entry['size'] < 0:
        errors.append(f'{name}: size must be a non-negative integer')
    if not str(entry['author']).strip():
        errors.append(f'{name}: author is empty')
    errors += [
        f'{name}: licence {licence!r} is not on the allow-list'
        for licence in [entry['licence'], *entry.get('also_licences', [])]
        if not is_allowed_licence(licence)
    ]
    if entry['licence_basis'] not in {'page', 'api', 'repo'}:
        errors.append(f'{name}: licence_basis must be page, api or repo')
    if entry['licence'] == 'Apache-2.0' and entry['licence_basis'] != 'repo':
        errors.append(f'{name}: Apache-2.0 is only accepted on the repo licence basis')
    if entry['licence_basis'] == 'repo' and entry['truth_ok']:
        errors.append(f'{name}: truth_ok must be false for a file licensed by its repository')
    errors += _facts_errors(entry) + _kind_errors(entry, ids)
    return errors


def _facts_errors(entry: dict[str, Any]) -> list[str]:
    facts = entry['facts']
    if entry['kind'] in VIDEO_KINDS and entry.get('probed', True):
        return [f'{entry["id"]}: facts lack {k}' for k in VIDEO_FACT_KEYS if k not in facts]
    return []


def _kind_errors(entry: dict[str, Any], ids: set[str]) -> list[str]:
    name = entry['id']
    errors: list[str] = []
    if entry['kind'] == 'derived':
        if not entry.get('derive', {}).get('op'):
            errors.append(f'{name}: derived file lacks its derive operation')
        missing = [d for d in entry.get('derived_from') or ['?'] if d not in ids]
        if missing:
            errors.append(f'{name}: derived_from names unknown files {missing}')
    if entry['kind'] in {'video_crafted', 'motion_crafted'}:
        allowed = {*VIDEO_REFUSALS, *MOTION_REFUSALS}
        if entry.get('expected_refusal') not in allowed:
            errors.append(f'{name}: expected_refusal must be one of {sorted(allowed)}')
    return errors


def validate_manifest(doc: dict[str, Any]) -> list[str]:
    """Every problem of a manifest document; an empty list means it is valid."""
    errors: list[str] = []
    if doc.get('schema') != SCHEMA or doc.get('set') != 'video_set_v':
        errors.append(f'schema must be {SCHEMA} and set video_set_v')
    if not isinstance(doc.get('files'), list):
        return [*errors, 'files must be a list']
    ids = {e.get('id') for e in doc['files']}
    seen_id: set[str] = set()
    seen_path: set[str] = set()
    for entry in doc['files']:
        if entry.get('id') in seen_id:
            errors.append(f'duplicate id {entry.get("id")}')
        if entry.get('path') in seen_path:
            errors.append(f'duplicate path {entry.get("path")}')
        seen_id.add(entry.get('id'))
        seen_path.add(entry.get('path'))
        errors += _entry_errors(entry, ids)
    return errors


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {'schema': SCHEMA, 'set': 'video_set_v', 'tools': {}, 'files': []}
    doc: dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    return doc


def save_manifest(path: Path, doc: dict[str, Any]) -> None:
    doc['files'] = sorted(doc['files'], key=lambda e: e['id'])
    write_json(path, doc)


def parse_size(text: str) -> int:
    match = re.fullmatch(r'(\d+)\s*([KMG]?)', text.strip(), re.IGNORECASE)
    if match is None:
        raise ValueError(f'size {text!r}: write a number of bytes, or a number with K, M or G')
    return (
        int(match.group(1)) * {'': 1, 'K': 1024, 'M': 1024**2, 'G': 1024**3}[match.group(2).upper()]
    )


# --- stream facts -------------------------------------------------------------------------------------------

_DURATION = re.compile(r'Duration: (\d+):(\d\d):(\d\d(?:\.\d+)?)')
_VIDEO = re.compile(
    r'Video: (?P<head>[^,]*), (?P<pix>[a-z0-9]+)(?:\((?P<colour>[^)]*)\))?, (?P<w>\d{2,5})x(?P<h>\d{2,5})'
)
_AUDIO = re.compile(r'Audio: (?P<codec>\w+).*?, (?P<rate>\d+) Hz')


def parse_ffmpeg_info(text: str) -> dict[str, Any]:
    """Stream facts from the banner of ``ffmpeg -i FILE`` (the product's ffmpeg has no ffprobe)."""
    facts: dict[str, Any] = {}
    if (m := re.search(r'Input #0, ([^,]+(?:,[a-z0-9_]+)*), from', text)) is not None:
        facts['container'] = m.group(1)
    if (m := _DURATION.search(text)) is not None:
        facts['duration_s'] = round(
            int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)), 3
        )
    if (m := _VIDEO.search(text)) is not None:
        head = m.group('head')
        tag = re.search(r'\((\w{4}) / 0x', head)
        profile = [
            p
            for p in re.findall(r'\(([^)]*)\)', head)
            if not p.endswith(('/', '0x')) and ' / ' not in p
        ]
        facts.update(video_codec=head.split()[0], pix_fmt=m.group('pix'), width=int(m.group('w')),
                     height=int(m.group('h')))  # fmt: skip
        if profile:
            facts['profile'] = profile[0]
        if tag:
            facts['codec_tag'] = tag.group(1)
        transfer = next((t for t in (m.group('colour') or '').split(',') if '/' in t), None)
        if transfer is not None:
            facts['transfer'] = transfer.strip().rsplit('/', 1)[1]
        if (f := re.search(r'([\d.]+) fps', text[m.end() :])) is not None:
            facts['fps'] = float(f.group(1))
        if (r := re.search(r'rotation of (-?[\d.]+) degrees', text)) is not None:
            facts['rotation_deg'] = float(r.group(1))
    if (sub := re.search(r'Subtitle: (\w+)', text)) is not None:
        facts['subtitle_codec'] = sub.group(1)
    if (a := _AUDIO.search(text)) is not None:
        facts.update(audio_codec=a.group('codec'), audio_rate=int(a.group('rate')))
    return facts


def run_tool(args: list[str], timeout_s: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout_s, check=False)  # nosec B603


def probe_facts(ffmpeg: str, path: Path) -> dict[str, Any]:
    """``ffmpeg -i`` exits 1 for want of an output; the banner on stderr is what is read."""
    done = run_tool([ffmpeg, '-hide_banner', '-nostdin', '-i', str(path)], PROBE_TIMEOUT_S)
    return parse_ffmpeg_info(done.stderr)


# --- fetch plan ---------------------------------------------------------------------------------------------


class BudgetExceededError(FetchError):
    """The planned download is above ``--max-bytes``."""


@dataclass
class Planned:
    """One file the fetch will put in the data folder."""

    id: str
    source_id: str
    url: str
    rel: str
    kind: str
    size: int | None
    licence: str
    licence_text: str
    author: str
    basis: str
    truth_ok: bool
    page: str = ''
    sha1: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def check_budget(items: list[Planned], max_bytes: int) -> int:
    """The planned total in bytes; refuses an unknown size and a total above ``max_bytes``."""
    unknown = [p.id for p in items if p.size is None]
    if unknown:
        raise FetchError(
            f'{len(unknown)} planned files have no size ({unknown[:3]}...): cannot plan the total'
        )
    total = sum(p.size or 0 for p in items)
    if total > max_bytes:
        raise BudgetExceededError(
            f'the plan is {total} bytes, above --max-bytes {max_bytes}: raise the budget or fetch fewer files'
        )
    return total


def print_plan(items: list[Planned], max_bytes: int) -> None:
    per_source: dict[str, list[int]] = {}
    for p in items:
        count_bytes = per_source.setdefault(p.source_id, [0, 0])
        count_bytes[0] += 1
        count_bytes[1] += p.size or 0
    for source, (count, size) in sorted(per_source.items()):
        print(f'  {source:<12} {count:>5} files {size:>16} bytes')
    print(
        f'planned total {sum(p.size or 0 for p in items)} bytes, budget {max_bytes} bytes',
        flush=True,
    )


def download_plan(items: list[Planned], root: Path, *, max_bytes: int) -> list[Path]:
    """Download every planned file under ``root``; the budget is checked before the first byte."""
    check_budget(items, max_bytes)
    done: list[Path] = []
    for p in items:
        dest = root / p.rel
        if not safe_relpath(p.rel):
            raise FetchError(f'refusing the unsafe path {p.rel!r}')
        cap = None if p.size is None else p.size + SIZE_SLACK
        done.append(download(p.url, dest, retries=5, max_bytes=cap))
        if p.source_id == 'commons':
            time.sleep(COMMONS_PAUSE_S)
    return done


def head_size(url: str) -> int:
    """``Content-Length`` of ``url`` by a HEAD request."""
    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=PROBE_TIMEOUT_S) as resp:  # nosec B310  https URL of a fixed source
        sent = resp.headers.get('Content-Length')
    if not sent or not sent.isdigit():
        raise FetchError(f'{url}: the server sent no Content-Length')
    return int(sent)


# --- Commons ------------------------------------------------------------------------------------------------

CLIP_CATEGORIES: Final = (
    'Videos of children', 'Videos of babies', 'Videos of dogs', 'Videos of cats', 'Videos of horses',
    'Videos of animals', 'Videos of beaches', 'Videos of swimming', 'Videos of concerts', 'Videos of music',
    'Videos of festivals', 'Videos of parades', 'Videos of fireworks', 'Videos of Christmas',
    'Videos of association football', 'Videos of sports', 'Videos of skiing', 'Videos of people',
    'Videos of people walking', 'Videos of markets', 'Videos of cities',
)  # fmt: skip
STILL_CATEGORY: Final = 'Featured pictures on Wikimedia Commons'
STILL_MAX_BYTES: Final = 5 * 1024**2
STILL_PAGE_LIMIT: Final = 1200
INFO_PROPS: Final = 'url|size|mime|user|sha1|extmetadata|metadata'


def _artist(meta: dict[str, Any]) -> str:
    raw = (meta.get('Artist') or {}).get('value', '')
    return html.unescape(re.sub(r'<[^>]+>', '', raw)).strip()


def _duration(info: dict[str, Any]) -> float | None:
    if isinstance(info.get('duration'), int | float):
        return float(info['duration'])
    for item in info.get('metadata') or []:
        if item.get('name') in {'length', 'duration', 'playtime_seconds'}:
            try:
                return float(item['value'])
            except (TypeError, ValueError):
                return None
    return None


def commons_file(page: dict[str, Any], category: str) -> dict[str, Any] | None:
    """Fields of one Commons file with an allowed licence, an uploader and a URL, else ``None``."""
    info = (page.get('imageinfo') or [{}])[0]
    meta = info.get('extmetadata') or {}
    try:
        licence = licence_id((meta.get('LicenseShortName') or {}).get('value', ''))
    except LicenceRefusedError:
        return None
    author = _artist(meta) or info.get('user', '')
    if not info.get('url') or not info.get('user') or not author:
        return None
    return {
        'id': f'cv_{page["pageid"]}', 'page_id': page['pageid'], 'category': category,
        'title': page['title'].removeprefix('File:'), 'url': info['url'].split('?', 1)[0],
        'page': info.get('descriptionurl', ''), 'licence': licence,
        'licence_text': (meta.get('LicenseShortName') or {}).get('value', ''), 'author': author,
        'size': int(info.get('size', 0)), 'mime': info.get('mime', ''), 'sha1': info.get('sha1'),
        'duration_s': _duration(info), 'width': info.get('width'), 'height': info.get('height'),
    }  # fmt: skip


def commons_clip(page: dict[str, Any], category: str) -> dict[str, Any] | None:
    """A Commons video of 10 to 120 s, at most ``MAX_CLIP_BYTES``, or ``None``."""
    got = commons_file(page, category)
    if (
        got is None
        or got['mime'] not in COMMONS_VIDEO_MIMES
        or not 0 < got['size'] <= MAX_CLIP_BYTES
    ):
        return None
    if got['duration_s'] is None or not CLIP_MIN_S <= got['duration_s'] <= CLIP_MAX_S:
        return None
    return got


def commons_still(page: dict[str, Any], category: str) -> dict[str, Any] | None:
    """A Commons JPEG of at most ``STILL_MAX_BYTES``, or ``None``."""
    got = commons_file(page, category)
    if got is None or got['mime'] != 'image/jpeg' or not 0 < got['size'] <= STILL_MAX_BYTES:
        return None
    return got


def select_clips(pool: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """``n`` files spread over the categories: round robin over seeded, sorted per-category lists."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for item in sorted(pool, key=lambda c: c['page_id']):
        by_cat.setdefault(item['category'], []).append(item)
    seen: set[str] = set()
    lists = []
    for cat in sorted(by_cat):
        unique = [c for c in by_cat[cat] if c['id'] not in seen]
        seen.update(c['id'] for c in unique)
        lists.append(seeded_sample(unique, len(unique), seed))
    chosen: list[dict[str, Any]] = []
    while len(chosen) < n and any(lists):
        for items in lists:
            if items and len(chosen) < n:
                chosen.append(items.pop(0))
    return sorted(chosen, key=lambda c: c['page_id'])


def require_clip_count(chosen: list[Any], minimum: int) -> None:
    if len(chosen) < minimum:
        raise FetchError(
            f'only {len(chosen)} Commons clips pass the licence and length bars, {minimum} are needed: '
            'report the count; the licence bar is not lowered'
        )


def _commons_get(**params: str) -> dict[str, Any]:
    time.sleep(COMMONS_PAUSE_S)
    return api_get(f'{API_URL}?{urllib.parse.urlencode({"format": "json", **params})}')


def commons_pages(category: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Files of one category with their image info (50 per request), stopping at ``limit`` pages."""
    params = {
        'action': 'query', 'generator': 'categorymembers', 'gcmtitle': f'Category:{category}',
        'gcmtype': 'file', 'gcmlimit': '50', 'prop': 'imageinfo', 'iiprop': INFO_PROPS,
        'iiextmetadatafilter': 'LicenseShortName|Artist',
    }  # fmt: skip
    pages: list[dict[str, Any]] = []
    while True:
        doc = _commons_get(**params)
        pages.extend(doc.get('query', {}).get('pages', {}).values())
        if 'continue' not in doc or (limit is not None and len(pages) >= limit):
            return pages
        params.update(doc['continue'])


def list_commons_clips() -> list[dict[str, Any]]:
    """Clips of every listed category and of its sub-categories (one level), licence-filtered."""
    pool: list[dict[str, Any]] = []
    for category in CLIP_CATEGORIES:
        names = [
            category,
            *(t.removeprefix('Category:') for t in proxy_commons.list_subcategories(category)),
        ]
        for name in names:
            pool += [c for p in commons_pages(name) if (c := commons_clip(p, category)) is not None]
    return pool


def planned_commons(clip: dict[str, Any], kind: str, folder: str, ext: str) -> Planned:
    return Planned(
        id=clip['id'], source_id='commons', url=clip['url'], rel=f'{folder}/{clip["id"]}.{ext}', kind=kind,
        size=clip['size'], licence=clip['licence'], licence_text=clip['licence_text'], author=clip['author'],
        basis='api', truth_ok=True, page=clip['page'], sha1=clip['sha1'],
        extra={'category': clip['category'], 'title': clip['title'], 'duration_s_api': clip['duration_s']},
    )  # fmt: skip


# --- Netflix (S3) -------------------------------------------------------------------------------------------

S3_BASE: Final = 'https://s3.amazonaws.com/download.opencontent.netflix.com'
NETFLIX_FILES: Final = (
    ('netflix_meridian', 'Meridian/Meridian_UHD4k5994_HDR_P3PQ.mp4', 850_587_087),
    ('netflix_chimera', 'Chimera/Chimera_DCI4k2398p_HDR_P3PQ.mp4', 2_533_440_911),
)
NETFLIX_DISCOVER: Final = ('netflix_sparks', 'sparks/', '.mp4')


def parse_s3_listing(xml: str) -> tuple[list[tuple[str, int]], str | None]:
    """``(key, size)`` pairs and the continuation token of an S3 ``ListObjectsV2`` answer."""
    keys = [(k, int(s)) for k, s in re.findall(r'<Key>([^<]+)</Key>\s*<Size>(\d+)</Size>', xml)]
    token = re.search(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', xml)
    return keys, token.group(1) if token and '<IsTruncated>true' in xml else None


def list_s3(prefix: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        query = {
            'list-type': '2',
            'prefix': prefix,
            **({'continuation-token': token} if token else {}),
        }
        req = urllib.request.Request(
            f'{S3_BASE}/?{urllib.parse.urlencode(query)}', headers={'User-Agent': USER_AGENT}
        )
        with urllib.request.urlopen(req, timeout=PROBE_TIMEOUT_S) as resp:  # nosec B310  fixed https bucket
            keys, token = parse_s3_listing(resp.read().decode('utf-8'))
        out += keys
        if token is None:
            return out


# --- fixed sources ------------------------------------------------------------------------------------------

FIXED_FILES: Final = (
    # id, source, url, rel, kind
    ('tos_1080p', 'tos', 'https://download.blender.org/demo/movies/ToS/tears_of_steel_1080p.mov',
     'films/tears_of_steel_1080p.mov', 'source'),
    ('tos_en_srt', 'tos', 'https://download.blender.org/demo/movies/ToS/subtitles/TOS-en.srt',
     'films/TOS-en.srt', 'subtitle'),
    ('sintel_1080p', 'sintel', 'https://download.blender.org/durian/movies/Sintel.2010.1080p.mkv',
     'films/Sintel.2010.1080p.mkv', 'source'),
    ('sintel_en_srt', 'sintel', 'https://download.blender.org/durian/subtitles/sintel_en.srt',
     'films/sintel_en.srt', 'subtitle'),
)  # fmt: skip
LIBRI_URL: Final = 'https://www.openslr.org/resources/12/test-clean.tar.gz'
LIBRI_CLIPS: Final = 30


def planned_fixed(overrides: dict[str, str]) -> list[Planned]:
    """The Blender films and subtitles; sizes by HEAD. ``overrides`` maps an id to a replacement URL."""
    out = []
    for fid, sid, url, rel, kind in FIXED_FILES:
        src = SOURCES[sid]
        use = overrides.get(fid, url)
        out.append(Planned(fid, sid, use, rel, kind, head_size(use), src.licence, src.licence, src.author,
                           src.basis, src.truth_ok, page=src.page))  # fmt: skip
    return out


def planned_netflix(overrides: dict[str, str]) -> tuple[list[Planned], list[str]]:
    """The Netflix HDR masters; the third title is looked for in the bucket and skipped when it has no mp4."""
    src = SOURCES['netflix']
    items = [
        Planned(fid, 'netflix', overrides.get(fid, f'{S3_BASE}/{key}'), f'netflix/{Path(key).name}', 'source',
                size, src.licence, src.licence, src.author, src.basis, src.truth_ok, page=src.page)
        for fid, key, size in NETFLIX_FILES
    ]  # fmt: skip
    fid, prefix, suffix = NETFLIX_DISCOVER
    found = [(k, s) for k, s in list_s3(prefix) if k.endswith(suffix)]
    skipped = (
        [] if found else [f'{fid}: no {suffix} under {prefix} in the bucket (only image sequences)']
    )
    for key, size in found[:1]:
        items.append(Planned(fid, 'netflix', f'{S3_BASE}/{key}', f'netflix/{Path(key).name}', 'source', size,
                             src.licence, src.licence, src.author, src.basis, src.truth_ok, page=src.page))  # fmt: skip
    return items, skipped


def planned_libri() -> Planned:
    src = SOURCES['librispeech']
    return Planned('librispeech_test_clean', 'librispeech', LIBRI_URL, 'librispeech/test-clean.tar.gz', 'audio',
                   head_size(LIBRI_URL), src.licence, src.licence, src.author, src.basis, src.truth_ok,
                   page=src.page, extra={'archive': True})  # fmt: skip


# --- existing public clips ----------------------------------------------------------------------------------

EXISTING_MANIFEST_REL: Final = Path('video_testset') / 'MANIFEST.json'
GOPRO_PREFIX: Final = 'gpmf/gpmf-parser__'


def existing_rows(existing_root: Path) -> list[dict[str, Any]]:
    """Rows of the old public manifest that belong to set V: the Jellyfin and ``derived_*`` clips and the
    gpmf-parser samples (never ``private/``, never the other GoPro-related repositories' files)."""
    rows = json.loads((existing_root / EXISTING_MANIFEST_REL).read_text(encoding='utf-8'))
    return [
        r for r in rows
        if r['file'].startswith(('jellyfin_', 'derived_', GOPRO_PREFIX))
    ]  # fmt: skip


def existing_source(row: dict[str, Any], existing_root: Path) -> Path:
    name = row['file']
    base = 'video_testset' if name.startswith('gpmf/') else 'video_testset_public'
    return existing_root / base / Path(name)


def link_existing(root: Path, existing_root: Path) -> list[dict[str, Any]]:
    """Hard link (else copy) the public clips already on disk into ``root`` and describe them."""
    entries = []
    for row in existing_rows(existing_root):
        gopro = row['file'].startswith('gpmf/') or 'Apache-2.0' in row['licence']
        src = SOURCES['gopro' if gopro else 'jellyfin']
        dest = root / 'existing' / Path(row['file']).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            try:
                os.link(existing_source(row, existing_root), dest)
            except OSError:
                shutil.copy2(existing_source(row, existing_root), dest)
        digest = sha256_file(dest)
        if digest != row['sha256']:
            raise FetchError(f'{dest}: sha256 differs from the old manifest ({row["file"]})')
        entries.append(new_entry(
            f'ex_{dest.stem}', dest, root, 'track' if dest.suffix == '.gpx' else 'source', src,
            source_url=src.page, licence_text=row['licence'], digest=digest,
            note=row.get('note', ''),
        ))  # fmt: skip
    return entries


# --- entries ------------------------------------------------------------------------------------------------


def new_entry(
    entry_id: str,
    path: Path,
    root: Path,
    kind: str,
    source: Source,
    *,
    source_url: str,
    licence_text: str,
    digest: str | None = None,
    author: str | None = None,
    licence: str | None = None,
    basis: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """A manifest entry of a file on disk; ``facts`` start empty and are probed later."""
    entry = {
        'id': entry_id, 'path': path.relative_to(root).as_posix(), 'kind': kind, 'source_id': source.id,
        'source_url': source_url, 'licence': licence or source.licence, 'licence_text': licence_text,
        'licence_basis': basis or source.basis, 'author': author or source.author,
        'sha256': digest or sha256_file(path), 'size': path.stat().st_size,
        'truth_ok': source.truth_ok and (basis or source.basis) != 'repo', 'facts': {},
    }  # fmt: skip
    entry.update({k: v for k, v in extra.items() if v not in ('', None)})
    return entry


def entry_of_planned(p: Planned, root: Path) -> dict[str, Any]:
    src = SOURCES[p.source_id]
    path = root / p.rel
    if (
        p.sha1 is not None
        and hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest() != p.sha1
    ):
        raise FetchError(
            f'{p.url}: the SHA-1 of the Commons record differs from the downloaded file'
        )
    return new_entry(p.id, path, root, p.kind, src, source_url=p.page or p.url, licence_text=p.licence_text,
                     author=p.author, licence=p.licence, basis=p.basis, **p.extra)  # fmt: skip


def extract_librispeech(archive: Path, root: Path, seed: int) -> list[dict[str, Any]]:
    """Pick ``LIBRI_CLIPS`` utterances of 10 s or more by their transcripts' lengths; extract them."""
    folder = root / 'librispeech'
    chosen: list[tuple[str, str]] = []
    with tarfile.open(archive, 'r:gz') as tar:
        trans = {}
        for member in tar:
            if member.name.endswith('.trans.txt'):
                handle = tar.extractfile(member)
                if handle is not None:
                    for line in handle.read().decode('utf-8').splitlines():
                        utt, text = line.split(' ', 1)
                        trans[utt] = text
        pool = sorted(u for u, t in trans.items() if len(t.split()) >= 28)
        chosen = [(u, trans[u]) for u in seeded_sample(pool, LIBRI_CLIPS, seed)]
        wanted = {
            f'LibriSpeech/test-clean/{u.split("-")[0]}/{u.split("-")[1]}/{u}.flac': (u, t)
            for u, t in chosen
        }
        out = []
        src = SOURCES['librispeech']
        for member in tar:
            if member.name in wanted:
                utt, text = wanted[member.name]
                dest = folder / f'{utt}.flac'
                folder.mkdir(parents=True, exist_ok=True)
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                dest.write_bytes(handle.read())
                out.append(new_entry(f'ls_{utt}', dest, root, 'audio', src, source_url=src.page,
                                     licence_text='CC BY 4.0', transcript=text))  # fmt: skip
    return out


# --- decode-timing sample -----------------------------------------------------------------------------------

DEFAULT_SAMPLE_BYTES: Final = 5 * 1024**3
SAMPLE_PLAN: Final = (
    # (field, value, how many); in this order, each file taken only while the budget holds
    ('id', 'ex_jellyfin_1080p_avc_3M', 1), ('id', 'ex_jellyfin_4k_hevc10_40M', 1),
    ('id', 'ex_derived_hevc_hev1_1080p', 1), ('op', 'av1_1080p', 2), ('op', 'phone_hevc', 2),
    ('op', 'phone_h264', 3), ('op', 'hdr10_excerpt', 2), ('op', 'rot90', 1), ('op', 'fps60', 1),
    ('op', 'uhd4k', 1), ('id', 'ex_derived_prores422hq_1080p', 1),
)  # fmt: skip
NOTES: Final = [
    (
        'The data folder is on the NAS bench area (coordinator decision, 1 December 2026: the NVMe disk is too '
        'full); `--sample-to` copies a decode-timing sample of at most 5 GB, the list `sample`, to local disk.'
    )
]


def _matches(entry: dict[str, Any], field_name: str, value: str) -> bool:
    if field_name == 'id':
        return bool(entry['id'] == value)
    return bool(entry.get('derive', {}).get('op') == value)


def select_sample(files: list[dict[str, Any]], max_bytes: int) -> list[str]:
    """The ids of the decode-timing sample: ``SAMPLE_PLAN`` in order, a file only while the total fits."""
    chosen: list[str] = []
    total = 0
    for field_name, value, count in SAMPLE_PLAN:
        taken = 0
        for entry in sorted(files, key=lambda e: e['id']):
            if taken >= count:
                break
            if (
                _matches(entry, field_name, value)
                and entry['id'] not in chosen
                and total + entry['size'] <= max_bytes
            ):
                chosen.append(entry['id'])
                total += entry['size']
                taken += 1
    return chosen


def copy_sample(root: Path, dest: Path, doc: dict[str, Any], max_bytes: int) -> list[Path]:
    """Copy the listed sample files (hash-checked) to ``dest`` on a local disk."""
    by_id = {e['id']: e for e in doc['files']}
    ids = doc.get('sample') or select_sample(doc['files'], max_bytes)
    total = sum(by_id[i]['size'] for i in ids)
    if total > max_bytes:
        raise BudgetExceededError(
            f'the sample is {total} bytes, above --sample-max-bytes {max_bytes}'
        )
    copied = []
    for sample_id in ids:
        entry = by_id[sample_id]
        out = dest / Path(entry['path']).name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / entry['path'], out)
        if sha256_file(out) != entry['sha256']:
            raise FetchError(f'{out}: sha256 differs from the manifest after the copy')
        copied.append(out)
    return copied


# --- the fetch command --------------------------------------------------------------------------------------

STILLS_NEEDED: Final = 90


def ffmpeg_version(ffmpeg: str) -> str:
    done = run_tool([ffmpeg, '-version'], PROBE_TIMEOUT_S)
    return done.stdout.splitlines()[0] if done.returncode == 0 and done.stdout else 'unknown'


def pinned_selection(doc: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The Commons clips and stills of the manifest's pin; chosen from the API only the first time."""
    if 'selection' in doc:
        pinned: dict[str, list[dict[str, Any]]] = doc['selection']
        return pinned
    clips = select_clips(list_commons_clips(), COMMONS_CLIPS, SEED)
    require_clip_count(clips, MIN_COMMONS_CLIPS)
    stills = [
        c
        for p in commons_pages(STILL_CATEGORY, STILL_PAGE_LIMIT)
        if (c := commons_still(p, 'still')) is not None
    ]
    chosen = select_clips(stills, STILLS_NEEDED, SEED)
    if len(chosen) < STILLS_NEEDED:
        raise FetchError(
            f'only {len(chosen)} Commons stills pass the bars, {STILLS_NEEDED} are needed'
        )
    doc['selection'] = {'clips': clips, 'stills': chosen}
    selected: dict[str, list[dict[str, Any]]] = doc['selection']
    return selected


def build_plan(doc: dict[str, Any], overrides: dict[str, str]) -> tuple[list[Planned], list[str]]:
    selection = pinned_selection(doc)
    items = planned_fixed(overrides)
    netflix, skipped = planned_netflix(overrides)
    items += netflix
    items.append(planned_libri())
    items += [
        planned_commons(c, 'source', 'commons', Path(c['url']).suffix.lstrip('.') or 'webm')
        for c in selection['clips']
    ]
    items += [planned_commons(c, 'still', 'stills', 'jpg') for c in selection['stills']]
    return items, skipped


def merge_entries(doc: dict[str, Any], entries: list[dict[str, Any]]) -> None:
    keep = {e['id']: e for e in doc['files']}
    keep.update({e['id']: e for e in entries})
    doc['files'] = list(keep.values())


def cmd_fetch(args: argparse.Namespace) -> int:
    doc = load_manifest(args.manifest)
    overrides = dict(kv.split('=', 1) for kv in args.override_url)
    items, skipped = build_plan(doc, overrides)
    print_plan(items, args.max_bytes)
    for note in skipped:
        print(f'  skipped: {note}')
    doc['skipped'] = skipped
    doc['notes'] = list(NOTES)
    check_budget(items, args.max_bytes)
    if args.plan_only:
        save_manifest(args.manifest, doc)
        return 0
    root: Path = args.data_root
    paths = dict(
        zip(
            (p.id for p in items), download_plan(items, root, max_bytes=args.max_bytes), strict=True
        )
    )
    entries = [entry_of_planned(p, root) for p in items if not p.extra.get('archive')]
    archive = paths['librispeech_test_clean']
    entries += extract_librispeech(archive, root, SEED)
    archive.unlink()
    entries += link_existing(root, args.existing_root)
    for entry in entries:
        if entry['kind'] in VIDEO_KINDS:
            entry['facts'] = probe_facts(args.ffmpeg, root / entry['path'])
    merge_entries(doc, entries)
    doc['tools'] = {'ffmpeg': ffmpeg_version(args.ffmpeg), 'ffmpeg_path': args.ffmpeg}
    doc['sample'] = select_sample(doc['files'], DEFAULT_SAMPLE_BYTES)
    save_manifest(args.manifest, doc)
    (root / 'ATTRIBUTION.txt').write_text(attribution_text(doc), encoding='utf-8')
    return 0


def attribution_text(doc: dict[str, Any]) -> str:
    lines = [
        'Video set V: sources, authors and licences (generated; the SHA-256 of each file is in the manifest).',
        '',
    ]
    lines += [
        f'{e["path"]}\t{e["licence"]}\t{e["author"]}\t{e["source_url"]}'
        for e in sorted(doc['files'], key=lambda e: e['path'])
    ]
    return '\n'.join(lines) + '\n'


# --- verify -------------------------------------------------------------------------------------------------


def verify(doc: dict[str, Any], root: Path, *, quick: bool) -> list[str]:
    """Problems of the manifest and of the files under ``root`` (sizes always, SHA-256 unless ``quick``)."""
    errors = validate_manifest(doc)
    for entry in doc['files']:
        path = root / entry['path']
        if not path.is_file():
            errors.append(f'{entry["id"]}: {entry["path"]} is missing')
        elif path.stat().st_size != entry['size']:
            errors.append(f'{entry["id"]}: size differs from the manifest')
        elif not quick and sha256_file(path) != entry['sha256']:
            errors.append(f'{entry["id"]}: sha256 differs from the manifest')
    return errors


def cmd_verify(args: argparse.Namespace) -> int:
    doc = load_manifest(args.manifest)
    errors = verify(doc, args.data_root, quick=args.quick) + coverage_errors(doc, args.stage)
    if args.stage != 'fetch':
        errors += crafted_disk_errors(doc, args.data_root)
    for line in errors:
        print(f'FAIL {line}')
    print(f'{len(doc["files"])} files, {len(errors)} problems')
    return 1 if errors else 0


DERIVE_MINIMA: Final = {
    'phone_h264': 150, 'phone_hevc': 60, 'av1_1080p': 10, 'rot90': 20, 'fps60': 10, 'uhd4k': 10,
    'hdr10_excerpt': 2, 'text_h264': 30, 'mov_text': 20, 'sidecar_video': 20, 'speech': 30,
}  # fmt: skip


def live_pairing_errors(files: list[dict[str, Any]]) -> list[str]:
    """A pair shares its ``ContentIdentifier``; a stem collision does not; the counts are the card's."""
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for e in files:
        if e['kind'] in {'live_still', 'live_clip'}:
            groups.setdefault(e['live_group'], {})[e['kind']] = e
    errors = []
    for name, both in sorted(groups.items()):
        if set(both) != {'live_still', 'live_clip'}:
            errors.append(f'{name}: a Live group needs its still and its clip')
            continue
        same = both['live_still']['content_identifier'] == both['live_clip']['content_identifier']
        if same == both['live_still']['stem_collision']:
            errors.append(
                f'{name}: identifiers {"match" if same else "differ"} but the group is a {"collision" if same else "pair"}'
            )
    pairs = sum(
        1 for g in groups.values() if g.get('live_still', {}).get('stem_collision') is False
    )
    if pairs < LIVE_PAIRS or len(groups) - pairs < LIVE_COLLISIONS:
        errors.append(
            f'{pairs} Live pairs and {len(groups) - pairs} collisions, {LIVE_PAIRS} and {LIVE_COLLISIONS} are needed'
        )
    return errors


def coverage_errors(doc: dict[str, Any], stage: str = 'all') -> list[str]:
    """What the card counts, checked on the manifest: clips, derives, crafted, motion, Live, queries."""
    files = doc['files']
    commons = [e for e in files if e['source_id'] == 'commons' and e['kind'] == 'source']
    errors = (
        [f'only {len(commons)} Commons clips, {MIN_COMMONS_CLIPS} are needed']
        if len(commons) < MIN_COMMONS_CLIPS
        else []
    )
    if stage == 'fetch':
        return errors
    ops = Counter(e.get('derive', {}).get('op') for e in files)
    errors += [f'{op}: {ops[op]} of {n} derives' for op, n in DERIVE_MINIMA.items() if ops[op] < n]
    kinds = Counter(e['kind'] for e in files)
    minima = {'video_crafted': len(CRAFTED_VIDEOS), 'live_still': LIVE_PAIRS + LIVE_COLLISIONS}
    errors += [
        f'{kind}: {kinds[kind]} of {n} files' for kind, n in minima.items() if kinds[kind] < n
    ]
    good = sum(1 for e in files if e['kind'] == 'motion' and e.get('form') != 'micro')
    if good < MOTION_GOOD_TOTAL:
        errors.append(f'motion: {good} of {MOTION_GOOD_TOTAL} good photos')
    cases = {e.get('case') for e in files if e['kind'] == 'motion_crafted'}
    errors += [
        f'motion: crafted case {c} is missing' for c in sorted(set(MOTION_CASE_REFUSAL) - cases)
    ]
    if len(doc.get('moment_queries') or []) < MIN_MOMENT_QUERIES and 'moment_queries' in doc:
        errors.append(f'fewer than {MIN_MOMENT_QUERIES} moment queries')
    return errors + live_pairing_errors(files)


def crafted_disk_errors(doc: dict[str, Any], root: Path) -> list[str]:
    """Each crafted video still shows the property its case promises (read back from its bytes)."""
    return [
        f'{e["id"]}: the file does not show the property of case {e["case"]}'
        for e in doc['files']
        if e['kind'] == 'video_crafted' and (root / e['path']).is_file()
        and not crafted_holds(e['case'], (root / e['path']).read_bytes())
    ]  # fmt: skip


# --- subtitles ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cue:
    start_s: float
    end_s: float
    text: str


_TIME = re.compile(r'(\d+):(\d\d):(\d\d)[,.](\d{3})')


def _seconds(text: str) -> float:
    m = _TIME.fullmatch(text.strip())
    if m is None:
        raise FetchError(f'bad cue time {text!r}')
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000


def parse_srt(text: str) -> list[Cue]:
    """The cues of an SRT file (the caption truth of the films)."""
    cues = []
    for block in re.split(r'\n\s*\n', text.replace('\r\n', '\n').strip()):
        lines = [ln for ln in block.split('\n') if ln.strip()]
        timing = next((i for i, ln in enumerate(lines) if '-->' in ln), None)
        if timing is None:
            continue
        start, end = (_seconds(p) for p in lines[timing].split('-->'))
        cues.append(Cue(start, end, '\n'.join(lines[timing + 1 :])))
    return cues


def rebase_cues(cues: list[Cue], start_s: float, length_s: float) -> list[Cue]:
    """The cues of the window ``[start_s, start_s + length_s)``, clipped to it and shifted to its start."""
    out = []
    for c in cues:
        lo, hi = max(c.start_s, start_s), min(c.end_s, start_s + length_s)
        if hi > lo:
            out.append(Cue(round(lo - start_s, 3), round(hi - start_s, 3), c.text))
    return out


def _stamp(seconds: float, sep: str) -> str:
    ms = round(seconds * 1000)
    return (
        f'{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}'
    )


def format_srt(cues: list[Cue]) -> str:
    return ''.join(
        f'{i}\n{_stamp(c.start_s, ",")} --> {_stamp(c.end_s, ",")}\n{c.text}\n\n'
        for i, c in enumerate(cues, 1)
    )


def format_vtt(cues: list[Cue]) -> str:
    body = ''.join(
        f'{_stamp(c.start_s, ".")} --> {_stamp(c.end_s, ".")}\n{c.text}\n\n' for c in cues
    )
    return f'WEBVTT\n\n{body}'


def pick_windows(cues: list[Cue], n: int, length_s: float, min_cues: int = 3) -> list[float]:
    """Start times of ``n`` windows of ``length_s`` holding at least ``min_cues`` cues, in order, not overlapping
    while the film has room, then overlapping by half a window."""
    starts: list[float] = []
    for step in (length_s, length_s / 2):
        starts = []
        edge = 0.0
        for c in sorted(cues, key=lambda x: x.start_s):
            if c.start_s < edge:
                continue
            begin = c.start_s
            if len(rebase_cues(cues, begin, length_s)) >= min_cues:
                starts.append(round(begin, 3))
                edge = begin + step
            if len(starts) == n:
                return starts
    return starts


# --- derive: ffmpeg argument lists (pure) -------------------------------------------------------------------

DERIVE_TIMEOUT_S: Final = 3600
DEFAULT_FONT: Final = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
AV1_ENCODERS: Final = {
    'libsvtav1': ['-c:v', 'libsvtav1', '-crf', '35', '-preset', '8'],
    'libaom-av1': [
        '-c:v',
        'libaom-av1',
        '-crf',
        '35',
        '-b:v',
        '0',
        '-cpu-used',
        '6',
        '-row-mt',
        '1',
    ],
    'librav1e': ['-c:v', 'librav1e', '-qp', '100', '-speed', '8'],
}
H264 = ['-c:v', 'libx264', '-preset', 'medium', '-crf', '23', '-pix_fmt', 'yuv420p']
AAC = ['-c:a', 'aac', '-b:a', '128k', '-ac', '2']
HDR10_X265 = (
    'hdr10=1:hdr10-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:'
    'master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):'
    'max-cll=1000,400:log-level=error'
)
PLANTED_STRINGS: Final = (
    'MAIN STREET', 'EXIT 14', 'WELCOME TO BRIGHTON BEACH', 'HAPPY BIRTHDAY EMMA', 'CAFE LUNA', 'PARKING LEVEL 3',
    'GOAL 2 0', 'ROYAL BLUE HOTEL', 'NO ENTRY', 'BUS STATION', 'FRESH BREAD', 'SUMMER SALE 40 PERCENT',
    'PLATFORM 9', 'OPEN DAILY 9 TO 5', 'KIDS ZONE', 'HARBOUR VIEW', 'BOOK FAIR 2026', 'CHRISTMAS MARKET',
    'LAKESIDE TRAIL', 'MUSEUM OF SCIENCE', 'SPEED LIMIT 30', 'GRAND OPENING', 'FERRY TO ISLAND',
    'WINTER FESTIVAL', 'PIZZA AND PASTA', 'SKI RENTAL', 'CONCERT HALL B', 'DOG PARK', 'TOWN SQUARE',
    'LOST AND FOUND',
)  # fmt: skip
BASE: Final = ['-hide_banner', '-nostdin', '-y', '-loglevel', 'error']


def phone_h264(src: str, out: str, threads: int) -> list[str]:
    scale = 'scale=w=1920:h=1080:force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30'
    return [*BASE, '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', scale, *H264, *AAC,
            '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def phone_hevc(src: str, out: str, threads: int) -> list[str]:
    scale = 'scale=w=1920:h=1080:force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30'
    return [*BASE, '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', scale, '-c:v', 'libx265', '-preset', 'fast',
            '-crf', '26', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1', '-x265-params', 'log-level=error', *AAC,
            '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def pick_av1_encoder(encoder_listing: str) -> str:
    """The first AV1 encoder of the build, in the order SVT-AV1, libaom, rav1e (read from ``ffmpeg -encoders``)."""
    for name in AV1_ENCODERS:
        if re.search(rf'^\s*V\S*\s+{re.escape(name)}\b', encoder_listing, re.MULTILINE):
            return name
    raise FetchError('this ffmpeg build has no AV1 encoder (libsvtav1, libaom-av1, librav1e)')


def av1_1080p(
    src: str, start_s: float, length_s: float, out: str, encoder: str, threads: int
) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1920:1080:flags=lanczos', *AV1_ENCODERS[encoder], '-pix_fmt', 'yuv420p', *AAC,
            '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def rot90(src: str, out: str) -> list[str]:
    """``-display_rotation`` is an input option: it sets the display matrix, the pictures are copied as they are."""
    return [*BASE, '-display_rotation', '90', '-i', src, '-c', 'copy', out]


def fps60(src: str, out: str, threads: int) -> list[str]:
    return [*BASE, '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', 'fps=60', *H264, '-c:a', 'copy',
            '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def uhd4k(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-an', '-vf', 'scale=3840:2160:flags=lanczos',
            '-c:v', 'libx265', '-preset', 'fast', '-crf', '28', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1',
            '-x265-params', 'log-level=error', '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def hdr10_excerpt(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-an', '-vf', 'scale=1920:-2:flags=lanczos',
            '-c:v', 'libx265', '-preset', 'medium', '-crf', '22', '-pix_fmt', 'yuv420p10le',
            '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv',
            '-tag:v', 'hvc1', '-x265-params', HDR10_X265, '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def drawtext_filter(textfile: str, font: str, start_s: float, end_s: float) -> str:
    """``textfile`` keeps the string out of the filtergraph escaping; ``expansion=none`` prints ``%`` as it is."""
    return (
        f'drawtext=fontfile={font}:textfile={textfile}:expansion=none:fontsize=h/12:fontcolor=white:box=1:'
        f"boxcolor=black@0.6:boxborderw=12:x=(w-text_w)/2:y=h-2*th:enable='between(t,{start_s:g},{end_s:g})'"
    )


def burned_text(
    src: str, textfile: str, font: str, span: tuple[float, float], out: str, threads: int
) -> list[str]:
    return [*BASE, '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', drawtext_filter(textfile, font, *span), *H264,
            '-c:a', 'copy', '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def mov_text(
    src: str, start_s: float, length_s: float, srt: str, out: str, threads: int
) -> list[str]:
    """Video from ``src``; the cues are an SRT already shifted to the window, so no subtitle seek is relied on."""
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-i', srt, '-map', '0:v:0', '-map', '0:a:0?',
            '-map', '1:0', '-vf', 'scale=1280:-2', *H264, *AAC, '-c:s', 'mov_text', '-metadata:s:s:0', 'language=eng',
            '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def sidecar_video(src: str, start_s: float, length_s: float, out: str, threads: int) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{length_s:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1280:-2', *H264, *AAC, '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def speech(clip: str, flac: str, out: str, threads: int) -> list[str]:
    """The picture loops until the utterance ends, so the transcript is the whole sound of the file."""
    return [*BASE, '-stream_loop', '-1', '-i', clip, '-i', flac, '-map', '0:v:0', '-map', '1:a:0', '-vf',
            'scale=1280:-2', *H264, *AAC, '-shortest', '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


# --- derive: the job list -----------------------------------------------------------------------------------

MBPS: Final = {
    'phone_h264': 4.0, 'phone_hevc': 2.5, 'av1_1080p': 2.0, 'rot90': 4.0, 'fps60': 6.0, 'uhd4k': 12.0,
    'hdr10_excerpt': 18.0, 'motion_clip': 4.0, 'live_clip': 4.0, 'text_h264': 4.0, 'mov_text': 2.5, 'sidecar_video': 2.5, 'speech': 1.5,
}  # fmt: skip
COUNTS: Final = {
    'phone_hevc': 60, 'av1_1080p': 10, 'rot90': 20, 'fps60': 10, 'uhd4k': 10, 'text_h264': 30, 'mov_text': 20,
    'sidecar_video': 20, 'speech': 30,
}  # fmt: skip
CAPTION_WINDOW_S: Final = 60.0
UHD_CLIP_S: Final = 10.0
AV1_CLIP_S: Final = 20.0
HDR_START_S: Final = 60.0
HDR_LENGTH_S: Final = 60.0


@dataclass
class Job:
    """One ffmpeg run: its output, inputs (manifest ids), argument list, size estimate and the files around it."""

    id: str
    op: str
    rel: str
    args: list[str]
    inputs: list[str]
    est_bytes: int
    support: dict[str, str] = field(default_factory=dict)
    sidecar: tuple[str, str] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _est(op: str, seconds: float) -> int:
    return int(MBPS[op] * 1e6 / 8 * seconds)


def _clip_seconds(entry: dict[str, Any]) -> float:
    return float(entry['facts'].get('duration_s') or 0.0)


class DerivePlanner:
    """Builds the card's derive jobs from the manifest's source entries; pure, no file is touched."""

    def __init__(self, files: list[dict[str, Any]], root: Path, *, encoder: str, threads: int, font: str,
                 films: dict[str, list[Cue]]) -> None:  # fmt: skip
        self.by_id = {e['id']: e for e in files}
        self.root, self.encoder, self.threads, self.font, self.films = (
            root,
            encoder,
            threads,
            font,
            films,
        )
        self.commons = sorted(
            e['id'] for e in files if e['source_id'] == 'commons' and e['kind'] == 'source'
        )

    def path(self, rel: str) -> str:
        return str(self.root / rel)

    def src(self, entry_id: str) -> str:
        return self.path(self.by_id[entry_id]['path'])

    def pick(self, ids: list[str], n: int, salt: int) -> list[str]:
        return sorted(seeded_sample(sorted(ids), n, SEED + salt))

    def phone(self) -> list[Job]:
        jobs = [
            Job(f'd_h264_{c}', 'phone_h264', f'derived/phone_h264/{c}.mp4',
                phone_h264(self.src(c), self.path(f'derived/phone_h264/{c}.mp4'), self.threads), [c],
                _est('phone_h264', _clip_seconds(self.by_id[c])))
            for c in self.commons
        ]  # fmt: skip
        for c in self.pick(self.commons, COUNTS['phone_hevc'], 1):
            rel = f'derived/phone_hevc/{c}.mov'
            jobs.append(Job(f'd_hevc_{c}', 'phone_hevc', rel, phone_hevc(self.src(c), self.path(rel), self.threads), [c],
                            _est('phone_hevc', _clip_seconds(self.by_id[c]))))  # fmt: skip
        return jobs

    def tos(self) -> list[Job]:
        tos = 'tos_1080p'
        jobs = []
        for i in range(COUNTS['av1_1080p']):
            start = 30.0 + i * 55
            rel = f'derived/av1/tos_{i:02d}.mp4'
            jobs.append(Job(f'd_av1_{i:02d}', 'av1_1080p', rel,
                            av1_1080p(self.src(tos), start, AV1_CLIP_S, self.path(rel), self.encoder, self.threads),
                            [tos], _est('av1_1080p', AV1_CLIP_S), meta={'time_offset_s': start, 'encoder': self.encoder}))  # fmt: skip
        for i in range(COUNTS['uhd4k']):
            start = 60.0 + i * 50
            rel = f'derived/uhd4k/tos_{i:02d}.mp4'
            jobs.append(Job(f'd_uhd_{i:02d}', 'uhd4k', rel, uhd4k(self.src(tos), start, UHD_CLIP_S, self.path(rel), self.threads),
                            [tos], _est('uhd4k', UHD_CLIP_S),
                            meta={'time_offset_s': start, 'note': 'upscaled from 1080p; a decode class, not a detail test'}))  # fmt: skip
        return jobs

    def hdr(self) -> list[Job]:
        out = []
        for e in sorted(
            (e for e in self.by_id.values() if e['source_id'] == 'netflix'), key=lambda e: e['id']
        ):
            rel = f'derived/hdr10/{e["id"]}.mp4'
            out.append(Job(f'd_hdr_{e["id"]}', 'hdr10_excerpt', rel,
                           hdr10_excerpt(self.src(e['id']), HDR_START_S, HDR_LENGTH_S, self.path(rel), self.threads),
                           [e['id']], _est('hdr10_excerpt', HDR_LENGTH_S),
                           meta={'time_offset_s': HDR_START_S,
                                 'note': 'HDR10 PQ, BT.2020 container, P3-D65 mastering display, 1000 nit'}))  # fmt: skip
        return out

    def captions(self) -> list[Job]:
        """Embedded ``mov_text`` and sidecar ``.srt``/``.vtt`` clips: 20 windows of each, half per film."""
        jobs: list[Job] = []
        per_film = COUNTS['mov_text'] // 2
        for film, source_id in (('tos', 'tos_1080p'), ('sintel', 'sintel_1080p')):
            cues = self.films[film]
            starts = pick_windows(cues, 2 * per_film, CAPTION_WINDOW_S)
            if len(starts) < 2 * per_film:
                raise FetchError(
                    f'{film}: only {len(starts)} caption windows of {2 * per_film} needed'
                )
            for i, start in enumerate(starts):
                window = rebase_cues(cues, start, CAPTION_WINDOW_S)
                caps = [{'start_s': c.start_s, 'end_s': c.end_s, 'text': c.text} for c in window]
                meta = {'time_offset_s': start, 'captions': caps}
                if i < per_film:
                    srt_rel = f'derived/support/{film}_{i:02d}.srt'
                    rel = f'derived/mov_text/{film}_{i:02d}.mp4'
                    jobs.append(Job(f'd_movtext_{film}_{i:02d}', 'mov_text', rel,
                                    mov_text(self.src(source_id), start, CAPTION_WINDOW_S, self.path(srt_rel), self.path(rel), self.threads),
                                    [source_id], _est('mov_text', CAPTION_WINDOW_S), support={srt_rel: format_srt(window)},
                                    meta={**meta, 'caption_track': 'embedded'}))  # fmt: skip
                else:
                    j = i - per_film
                    rel = f'derived/sidecar/{film}_{j:02d}.mp4'
                    ext = 'srt' if j % 2 == 0 else 'vtt'
                    text = format_srt(window) if ext == 'srt' else format_vtt(window)
                    jobs.append(Job(f'd_sidecar_{film}_{j:02d}', 'sidecar_video', rel,
                                    sidecar_video(self.src(source_id), start, CAPTION_WINDOW_S, self.path(rel), self.threads),
                                    [source_id], _est('sidecar_video', CAPTION_WINDOW_S),
                                    sidecar=(f'derived/sidecar/{film}_{j:02d}.{ext}', text),
                                    meta={**meta, 'caption_track': ext}))  # fmt: skip
        return jobs

    def speech_jobs(self) -> list[Job]:
        flacs = sorted(
            (
                e
                for e in self.by_id.values()
                if e['source_id'] == 'librispeech' and e['kind'] == 'audio'
            ),
            key=lambda e: e['id'],
        )
        clips = pick_speech_clips([self.by_id[c] for c in self.commons], COUNTS['speech'])
        jobs = []
        for clip, flac in zip(clips, flacs, strict=False):
            rel = f'derived/speech/{clip["id"]}__{flac["id"]}.mp4'
            jobs.append(Job(f'd_speech_{clip["id"]}', 'speech', rel,
                            speech(self.src(clip['id']), self.path(flac['path']), self.path(rel), self.threads),
                            [clip['id'], flac['id']], _est('speech', 35.0), meta={'transcript': flac.get('transcript', '')}))  # fmt: skip
        return jobs

    def stage_two(self, phone_ids: list[str]) -> list[Job]:
        """Jobs that read a phone-like file: rotation, 60 fps and the burned-in strings."""
        by_clip = {j.split('d_h264_', 1)[1]: j for j in phone_ids}
        jobs = []
        for c in self.pick(list(by_clip), COUNTS['rot90'], 2):
            rel = f'derived/rot90/{c}.mp4'
            jobs.append(Job(f'd_rot90_{c}', 'rot90', rel, rot90(self.path(f'derived/phone_h264/{c}.mp4'), self.path(rel)),
                            [by_clip[c]], _est('rot90', _clip_seconds(self.by_id[c])), meta={'rotation_deg': 90}))  # fmt: skip
        for c in self.pick(list(by_clip), COUNTS['fps60'], 3):
            rel = f'derived/fps60/{c}.mp4'
            jobs.append(Job(f'd_fps60_{c}', 'fps60', rel, fps60(self.path(f'derived/phone_h264/{c}.mp4'), self.path(rel), self.threads),
                            [by_clip[c]], _est('fps60', _clip_seconds(self.by_id[c]))))  # fmt: skip
        for i, c in enumerate(self.pick(list(by_clip), COUNTS['text_h264'], 4)):
            text = PLANTED_STRINGS[i]
            span = (1.0 + i % 4, 6.0 + i % 4)
            rel, txt = f'derived/text/{c}.mp4', f'derived/support/text_{i:02d}.txt'
            jobs.append(Job(f'd_text_{c}', 'text_h264', rel,
                            burned_text(self.path(f'derived/phone_h264/{c}.mp4'), self.path(txt), self.font, span, self.path(rel), self.threads),
                            [by_clip[c]], _est('text_h264', _clip_seconds(self.by_id[c])), support={txt: text},
                            meta={'text_spans': [{'text': text, 'start_s': span[0], 'end_s': span[1]}]}))  # fmt: skip
        return jobs

    def media_clips(self) -> list[Job]:
        """Three-second clips for the Android motion photos and the Live Photo pairs."""
        jobs = []
        for c in self.pick(self.commons, MOTION_GOOD_TOTAL, 5):
            rel = f'derived/motion_clip/{c}.mp4'
            jobs.append(Job(f'd_motion_{c}', 'motion_clip', rel, motion_clip(self.src(c), 1.0, self.path(rel), self.threads),
                            [c], _est('motion_clip', MOTION_CLIP_S), meta={'time_offset_s': 1.0}))  # fmt: skip
        for c in self.pick(self.commons, LIVE_PAIRS + LIVE_COLLISIONS, 6):
            rel = f'derived/live_clip/{c}.mov'
            jobs.append(Job(f'd_live_{c}', 'live_clip', rel, live_clip(self.src(c), 1.0, self.path(rel), self.threads),
                            [c], _est('live_clip', MOTION_CLIP_S), meta={'time_offset_s': 1.0}))  # fmt: skip
        return jobs

    def stage_one(self) -> list[Job]:
        return [
            *self.phone(),
            *self.tos(),
            *self.hdr(),
            *self.captions(),
            *self.speech_jobs(),
            *self.media_clips(),
        ]


def pick_speech_clips(commons: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """CC0 and public-domain clips first (the card asks for 30 CC0 clips), then the others by id."""
    free = sorted((c for c in commons if c['licence'] in {'CC0-1.0', 'PD'}), key=lambda c: c['id'])
    rest = sorted(
        (c for c in commons if c['licence'] not in {'CC0-1.0', 'PD'}), key=lambda c: c['id']
    )
    return [*free, *rest][:n]


def portable(args: list[str], root: Path) -> list[str]:
    """The argument list with the data folder written as ``$ROOT`` (the manifest never names a disk)."""
    return [a.replace(str(root), '$ROOT') for a in args]


# --- the derive command -------------------------------------------------------------------------------------


def run_ffmpeg(ffmpeg: str, args: list[str]) -> None:
    done = run_tool([ffmpeg, *args], DERIVE_TIMEOUT_S)
    if done.returncode != 0:
        raise FetchError(f'ffmpeg failed ({done.returncode}) for {args[-1]}: {done.stderr[-400:]}')


def check_derive_budget(jobs: list[Job], max_bytes: int) -> int:
    total = sum(j.est_bytes for j in jobs)
    print(
        f'planned derives: {len(jobs)} files, about {total} bytes, budget {max_bytes} bytes',
        flush=True,
    )
    if total > max_bytes:
        raise BudgetExceededError(
            f'the derives are about {total} bytes, above --max-bytes {max_bytes}'
        )
    return total


def run_job(job: Job, root: Path, ffmpeg: str) -> None:
    out = root / job.rel
    if out.is_file() and out.stat().st_size > 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for rel, text in job.support.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding='utf-8')
    partial = out.with_name(f'partial_{out.name}')
    run_ffmpeg(ffmpeg, [*job.args[:-1], str(partial)])
    partial.replace(out)
    if job.sidecar is not None:
        (root / job.sidecar[0]).write_text(job.sidecar[1], encoding='utf-8')


def derived_entries(
    job: Job, root: Path, by_id: dict[str, dict[str, Any]], ffmpeg: str
) -> list[dict[str, Any]]:
    """The manifest entries of one finished job: the file and, for a sidecar job, its caption file."""
    parents = [by_id[i] for i in job.inputs]
    first = parents[0]
    licences = list(dict.fromkeys(p['licence'] for p in parents))
    source = SOURCES[first['source_id']]
    path = root / job.rel
    entry = new_entry(
        job.id, path, root, 'derived', source, source_url=first['source_url'], licence_text=first['licence_text'],
        author='; '.join(dict.fromkeys(p['author'] for p in parents)), licence=licences[0],
        basis=first['licence_basis'], derived_from=job.inputs, also_licences=licences[1:],
        derive={'op': job.op, 'args': portable(job.args, root)}, **job.meta,
    )  # fmt: skip
    entry['truth_ok'] = all(p['truth_ok'] for p in parents)
    entry['facts'] = probe_facts(ffmpeg, path)
    out = [entry]
    if job.sidecar is not None:
        side = root / job.sidecar[0]
        out.append(new_entry(f'{job.id}_cues', side, root, 'sidecar', source, source_url=first['source_url'],
                             licence_text=first['licence_text'], author=entry['author'], licence=licences[0],
                             basis=first['licence_basis'], derived_from=[job.id], captions=job.meta['captions']))  # fmt: skip
        out[-1]['truth_ok'] = entry['truth_ok']
    return out


def run_stage(jobs: list[Job], root: Path, ffmpeg: str, workers: int) -> None:
    """Run one stage's jobs on a bounded pool; the first failure stops the stage with its ffmpeg message."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(run_job, j, root, ffmpeg) for j in jobs]:
            future.result()


def cmd_derive(args: argparse.Namespace) -> int:
    doc = load_manifest(args.manifest)
    root: Path = args.data_root
    encoder = pick_av1_encoder(
        run_tool([args.ffmpeg, '-hide_banner', '-encoders'], PROBE_TIMEOUT_S).stdout
    )
    films = {
        'tos': parse_srt((root / 'films/TOS-en.srt').read_text(encoding='utf-8', errors='replace')),
        'sintel': parse_srt(
            (root / 'films/sintel_en.srt').read_text(encoding='utf-8', errors='replace')
        ),
    }
    planner = DerivePlanner(
        doc['files'], root, encoder=encoder, threads=args.threads, font=args.font, films=films
    )
    one = planner.stage_one()
    two = planner.stage_two([j.id for j in one if j.op == 'phone_h264'])
    check_derive_budget([*one, *two], args.max_bytes)
    if args.plan_only:
        return 0
    for stage in (one, two):
        run_stage(stage, root, args.ffmpeg, args.jobs)
        by_id = {e['id']: e for e in doc['files']}
        for job in stage:
            merge_entries(doc, derived_entries(job, root, by_id, args.ffmpeg))
    merge_entries(doc, build_crafted_videos(root, args.ffmpeg))
    merge_entries(doc, build_live_motion(root, doc, args.exiftool, args.ffmpeg))
    doc['tools'] = {**doc.get('tools', {}), 'ffmpeg': ffmpeg_version(args.ffmpeg), 'ffmpeg_path': args.ffmpeg,
                    'av1_encoder': encoder}  # fmt: skip
    doc['sample'] = select_sample(doc['files'], DEFAULT_SAMPLE_BYTES)
    save_manifest(args.manifest, doc)
    return 0


# --- crafted videos (bytes of ISO base media boxes, patched in place) ----------------------------------------

CRAFTED_BASE_ARGS: Final = [
    *('-hide_banner', '-nostdin', '-y', '-loglevel', 'error', '-f', 'lavfi', '-i'),
    'testsrc2=size=640x360:rate=30:duration=2', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
]  # fmt: skip
SEVEN_HOURS_S: Final = 7 * 3600
FRAME_SIDE: Final = 20000
MAX_SAMPLE: Final = 0x80000000


def iter_boxes(
    data: bytes, start: int = 0, end: int | None = None
) -> list[tuple[str, int, int, int]]:
    """``(type, offset, size, header length)`` of the boxes in ``data[start:end]``; a box that runs past ``end``
    is clipped to it, so a truncated file still shows its last box."""
    stop = len(data) if end is None else end
    found = []
    pos = start
    while pos + 8 <= stop:
        size = int.from_bytes(data[pos : pos + 4], 'big')
        kind = data[pos + 4 : pos + 8].decode('latin-1')
        header = 8
        if size == 1 and pos + 16 <= stop:
            size, header = int.from_bytes(data[pos + 8 : pos + 16], 'big'), 16
        elif size == 0:
            size = stop - pos
        if size < header:
            break
        found.append((kind, pos, min(size, stop - pos), header))
        pos += size
    return found


def find_box(data: bytes, path: tuple[str, ...]) -> tuple[int, int, int] | None:
    """``(offset, size, header length)`` of the box at ``path`` (``moov``, ``trak``, ... ``stco``), first match."""
    start, end = 0, len(data)
    box: tuple[int, int, int] | None = None
    for name in path:
        hit = next(((o, s, h) for k, o, s, h in iter_boxes(data, start, end) if k == name), None)
        if hit is None:
            return None
        box = hit
        start, end = hit[0] + hit[2], hit[0] + hit[1]
    return box


def _u32(buf: bytearray | bytes, at: int) -> int:
    return int.from_bytes(buf[at : at + 4], 'big')


def _put32(buf: bytearray, at: int, value: int) -> None:
    buf[at : at + 4] = value.to_bytes(4, 'big')


def _payload(data: bytes, path: tuple[str, ...]) -> int:
    box = find_box(data, path)
    if box is None:
        raise FetchError(f'the base file has no {"/".join(path)} box')
    return box[0] + box[2]


TRAK = ('moov', 'trak')
PATHS: Final = {
    'mvhd': ('moov', 'mvhd'), 'tkhd': (*TRAK, 'tkhd'), 'mdhd': (*TRAK, 'mdia', 'mdhd'),
    'stsd': (*TRAK, 'mdia', 'minf', 'stbl', 'stsd'), 'stsz': (*TRAK, 'mdia', 'minf', 'stbl', 'stsz'),
    'stco': (*TRAK, 'mdia', 'minf', 'stbl', 'stco'),
}  # fmt: skip


def set_durations(data: bytes, seconds: int) -> bytes:
    """mvhd, tkhd (movie timescale) and mdhd (track timescale) durations of a version 0 file, in seconds."""
    buf = bytearray(data)
    mvhd, tkhd, mdhd = (_payload(data, PATHS[k]) for k in ('mvhd', 'tkhd', 'mdhd'))
    if buf[mvhd] or buf[tkhd] or buf[mdhd]:
        raise FetchError(
            'the base file uses 64-bit box versions; the patches here are for version 0'
        )
    movie_scale, track_scale = _u32(buf, mvhd + 12), _u32(buf, mdhd + 12)
    _put32(buf, mvhd + 16, seconds * movie_scale)
    _put32(buf, tkhd + 20, seconds * movie_scale)
    _put32(buf, mdhd + 16, seconds * track_scale)
    return bytes(buf)


def set_frame(data: bytes, side: int) -> bytes:
    """The picture size in the track header (16.16 fixed point) and in the sample entry (two 16-bit fields)."""
    buf = bytearray(data)
    tkhd = _payload(data, PATHS['tkhd'])
    _put32(buf, tkhd + 76, side << 16)
    _put32(buf, tkhd + 80, side << 16)
    entry = (
        _payload(data, PATHS['stsd']) + 8
    )  # past version/flags and the entry count: the first sample entry
    buf[entry + 32 : entry + 36] = side.to_bytes(2, 'big') * 2
    return bytes(buf)


def craft_video(case: str, base: bytes) -> bytes:
    """The bytes of one crafted bad video made from the valid ``base``."""
    if case == 'not_a_video':
        return b'This is plain text, not a video.\n' * 8
    moov = find_box(base, ('moov',))
    if moov is None:
        raise FetchError('the base file has no moov box')
    if case == 'truncated_moov':
        return base[: moov[0] + moov[1] // 2]
    if case == 'no_moov':
        return base[: moov[0] + 4] + b'free' + base[moov[0] + 8 :]
    if case == 'duration_zero':
        return set_durations(base, 0)
    if case == 'duration_seven_hours':
        return set_durations(base, SEVEN_HOURS_S)
    if case == 'frame_20000_square':
        return set_frame(base, FRAME_SIDE)
    buf = bytearray(base)
    if case == 'sample_offset_past_end':
        _put32(buf, _payload(base, PATHS['stco']) + 8, len(base) + 4096)
    elif case == 'sample_size_2gib':
        stsz = _payload(base, PATHS['stsz'])
        _put32(buf, stsz + 4 if _u32(base, stsz + 4) else stsz + 12, MAX_SAMPLE)
    else:
        raise FetchError(f'unknown crafted case {case!r}')
    return bytes(buf)


CRAFTED_VIDEOS: Final = {
    'not_a_video': 'video_unreadable', 'truncated_moov': 'video_unreadable', 'no_moov': 'video_unreadable',
    'sample_offset_past_end': 'video_unreadable', 'sample_size_2gib': 'video_unreadable',
    'duration_zero': 'video_unreadable', 'frame_20000_square': 'video_too_large',
    'duration_seven_hours': 'video_too_long',
}  # fmt: skip


def crafted_facts(data: bytes) -> dict[str, Any]:
    """What a crafted file claims, read back from its boxes (the check ``--verify`` makes)."""
    facts: dict[str, Any] = {'has_moov': find_box(data, ('moov',)) is not None}
    if not facts['has_moov'] or any(find_box(data, PATHS[k]) is None for k in PATHS):
        return facts
    mvhd, tkhd = _payload(data, PATHS['mvhd']), _payload(data, PATHS['tkhd'])
    facts.update(
        duration_s=_u32(data, mvhd + 16) / max(_u32(data, mvhd + 12), 1),
        width=_u32(data, tkhd + 76) >> 16,
        height=_u32(data, tkhd + 80) >> 16,
        first_chunk_offset=_u32(data, _payload(data, PATHS['stco']) + 8),
        file_size=len(data),
    )
    stsz = _payload(data, PATHS['stsz'])
    facts['first_sample_size'] = _u32(data, stsz + 4) or _u32(data, stsz + 12)
    return facts


def _moov_runs_past_the_end(data: bytes) -> bool:
    moov = find_box(data, ('moov',))
    return moov is not None and _u32(data, moov[0]) > len(data) - moov[0]


def crafted_holds(case: str, data: bytes) -> bool:
    """Whether ``data`` shows the property its case promises."""
    facts = crafted_facts(data)
    checks = {
        'not_a_video': lambda: data.startswith(b'This is plain text') and not facts['has_moov'],
        'truncated_moov': lambda: facts['has_moov'] and _moov_runs_past_the_end(data),
        'no_moov': lambda: not facts['has_moov'],
        'sample_offset_past_end': lambda: facts.get('first_chunk_offset', 0) > len(data),
        'sample_size_2gib': lambda: facts.get('first_sample_size') == MAX_SAMPLE,
        'duration_zero': lambda: facts.get('duration_s') == 0,
        'frame_20000_square': lambda: (
            (facts.get('width'), facts.get('height')) == (FRAME_SIDE, FRAME_SIDE)
        ),
        'duration_seven_hours': lambda: facts.get('duration_s') == SEVEN_HOURS_S,
    }
    return bool(checks[case]())


def build_crafted_videos(root: Path, ffmpeg: str) -> list[dict[str, Any]]:
    """Eight crafted bad videos cut from one small valid file made by the product ffmpeg."""
    folder = root / 'crafted'
    folder.mkdir(parents=True, exist_ok=True)
    base_path = folder / 'partial_base.mp4'
    run_ffmpeg(ffmpeg, [*CRAFTED_BASE_ARGS, str(base_path)])
    base = base_path.read_bytes()
    base_path.unlink()
    src = SOURCES['crafted']
    entries = []
    for case, refusal in CRAFTED_VIDEOS.items():
        data = craft_video(case, base)
        if not crafted_holds(case, data):
            raise FetchError(f'crafted case {case} does not show its property')
        path = folder / f'{case}.mp4'
        path.write_bytes(data)
        entries.append(new_entry(f'crafted_{case}', path, root, 'video_crafted', src, source_url=src.page,
                                 licence_text='CC0 1.0', expected_refusal=refusal, case=case))  # fmt: skip
        entries[-1]['truth_ok'] = False
    return entries


# --- Android motion photos and Apple Live Photos --------------------------------------------------------------

MOTION_GOOD_TOTAL: Final = 30  # ``MOTION_GOOD`` of chapter 9 plus the rest
LIVE_PAIRS: Final = 30
LIVE_COLLISIONS: Final = 10
MOTION_CLIP_S: Final = 3.0
APPLE_MODEL: Final = 'iPhone 15 Pro'
MOTION_CASE_REFUSAL: Final = {
    'length_past_the_file': 'outside_file', 'length_is_the_file_size': 'outside_file',
    'length_is_the_file_size_plus_one': 'outside_file', 'start_inside_the_jpeg_data': 'image_end',
    'start_ten_bytes_before_the_jpeg_end': 'image_end', 'length_minus_one': 'bad_directory',
    'length_minus_one_thousand': 'bad_directory', 'length_int64_max': 'too_large',
    'length_wraps_32_bits': 'too_large', 'length_zero': 'empty', 'length_not_a_number': 'bad_directory',
    'padding_past_the_end': 'outside_file',
    # the older MicroVideo form (a Pixel 2 and 3 file) counts the clip from the end of the file
    'micro_offset_past_the_file': 'outside_file', 'micro_offset_zero': 'empty',
}  # fmt: skip
MICRO_PAST_FILE: Final = 60_000_000


def motion_clip(src: str, start_s: float, out: str, threads: int) -> list[str]:
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{MOTION_CLIP_S:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1280:-2', *H264, *AAC, '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def live_clip(src: str, start_s: float, out: str, threads: int) -> list[str]:
    """An iPhone-like clip: HEVC tagged ``hvc1`` in a QuickTime file, with sound."""
    return [*BASE, '-ss', f'{start_s:g}', '-t', f'{MOTION_CLIP_S:g}', '-i', src, '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', 'scale=1280:-2', '-c:v', 'libx265', '-preset', 'fast', '-crf', '26', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1',
            '-x265-params', 'log-level=error', *AAC, '-movflags', '+faststart', '-threads', str(threads), out]  # fmt: skip


def legacy_packet(offset: int) -> str:
    """The XMP of the older Pixel form: ``GCamera:MicroVideo`` and the clip's length counted from the file end."""
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
        'xmlns:GCamera="http://ns.google.com/photos/1.0/camera/" GCamera:MicroVideo="1" '
        f'GCamera:MicroVideoVersion="1" GCamera:MicroVideoOffset="{offset}" '
        'GCamera:MicroVideoPresentationTimestampUs="0"/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    )


def apple_makernote(content_id: str) -> bytes:
    """An Apple maker note holding only tag 0x0011 ``ContentIdentifier`` (https://exiftool.org/TagNames/Apple.html):
    the ``Apple iOS`` header, a big-endian IFD of one ASCII entry, its value after the IFD; offsets count from the
    start of the note. ExifTool cannot create the tag in a file without a maker note, so the note is written whole."""
    value = content_id.encode('ascii') + b'\x00'
    entry = (
        (0x0011).to_bytes(2, 'big')
        + (2).to_bytes(2, 'big')
        + len(value).to_bytes(4, 'big')
        + (32).to_bytes(4, 'big')
    )
    return b'Apple iOS\x00\x00\x01MM' + (1).to_bytes(2, 'big') + entry + bytes(4) + value


def live_ids(n: int) -> list[str]:
    """``n`` stable content identifiers (UUIDs, upper case as an iPhone writes them)."""
    return [str(uuid.uuid5(uuid.NAMESPACE_URL, f'video_set_v/live/{i}')).upper() for i in range(n)]


def exiftool_still_args(exiftool: str, still: str, note: str) -> list[str]:
    return [
        exiftool,
        '-overwrite_original',
        '-Make=Apple',
        f'-Model={APPLE_MODEL}',
        f'-MakerNotes<={note}',
        still,
    ]


def exiftool_clip_args(exiftool: str, clip: str, content_id: str) -> list[str]:
    return [exiftool, '-overwrite_original', f'-Keys:ContentIdentifier={content_id}', clip]


def motion_plan() -> list[tuple[str, str | None, int, str]]:
    """``(file name, case, clip index, form)`` of every Android file in the order the stills are given out. The
    first 20 are what chapter 9's ``make_motion`` writes (8 good, its crafted cases, the padding case); the rest
    are good files up to ``MOTION_GOOD_TOTAL``, then two good and two crafted files of the older ``MicroVideo`` form."""
    plan: list[tuple[str, str | None, int, str]] = [
        (f'good{i:02d}MP.jpg', None, 0, 'make') for i in range(MOTION_GOOD)
    ]
    plan += [(f'bad_{case}MP.jpg', case, 0, 'make') for case in (*CRAFTED, 'padding_past_the_end')]
    plan += [
        (f'good{i:02d}MP.jpg', None, i, 'android') for i in range(MOTION_GOOD, MOTION_GOOD_TOTAL)
    ]
    plan += [(f'legacy_good{i:02d}MP.jpg', None, i, 'micro') for i in range(2)]
    plan += [
        (f'bad_{case}MP.jpg', case, 0, 'micro')
        for case in ('micro_offset_past_the_file', 'micro_offset_zero')
    ]
    return plan


def micro_offset(case: str | None, clip_len: int) -> int:
    """The ``MicroVideoOffset`` of an older-form file: the clip's length, or a crafted claim."""
    return {'micro_offset_past_the_file': MICRO_PAST_FILE, 'micro_offset_zero': 0}.get(
        case or '', clip_len
    )


def _licence_fields(parents: list[dict[str, Any]]) -> dict[str, Any]:
    first = parents[0]
    return {
        'author': '; '.join(dict.fromkeys(p['author'] for p in parents)), 'licence': first['licence'],
        'basis': first['licence_basis'], 'licence_text': first['licence_text'],
        'also_licences': list(dict.fromkeys(p['licence'] for p in parents[1:] if p['licence'] != first['licence'])),
    }  # fmt: skip


def _file_entry(
    root: Path, path: Path, entry_id: str, kind: str, parents: list[dict[str, Any]], **extra: Any
) -> dict[str, Any]:
    fields = _licence_fields(parents)
    entry = new_entry(entry_id, path, root, kind, SOURCES[parents[0]['source_id']], source_url=parents[0]['source_url'],
                      derived_from=[p['id'] for p in parents], **fields, **extra)  # fmt: skip
    entry['truth_ok'] = False
    return entry


def build_android(
    root: Path, stills: list[dict[str, Any]], clips: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The motion-photo files of ``motion_plan``: chapter 9's ``make_motion`` writes the first 20 (good files and
    its crafted range cases), ``write_motion_photo`` the other good ones, and the older form is written here."""
    plan = motion_plan()
    paths = [root / s['path'] for s in stills[: len(plan)]]
    clip_bytes = [(root / c['path']).read_bytes() for c in clips]
    tree = WorkTree(root / 'live_motion')
    sources = [
        MotionSource(
            'commons-stills', 'https://commons.wikimedia.org/', 'per file; see the set manifest'
        )
    ]
    with ExifToolSession() as exif:
        make_motion(
            tree, paths[: MOTION_GOOD + len(CRAFTED) + 1], root / clips[0]['path'], sources, exif
        )
        for index, (name, case, clip, form) in enumerate(plan):
            if form == 'android':
                write_motion_photo(tree, exif, paths[index], clip_bytes[clip], name, None)
            elif form == 'micro':
                out = tree.copy(paths[index], 'motion', 'photos', name)
                exif.write_xmp(
                    out, legacy_packet(micro_offset(case, len(clip_bytes[clip]))).encode()
                )
                with out.open('ab') as handle:
                    handle.write(clip_bytes[clip])
    folder = tree.under('motion', 'photos')
    return [
        _file_entry(root, folder / name, f'm_{Path(name).stem}', 'motion' if case is None else 'motion_crafted',
                    [stills[index], clips[clip]], case=case,
                    expected_refusal=MOTION_CASE_REFUSAL[case] if case else None, form=form)
        for index, (name, case, clip, form) in enumerate(plan)
    ]  # fmt: skip


def build_live(
    root: Path, stills: list[dict[str, Any]], clips: list[dict[str, Any]], exiftool: str
) -> list[dict[str, Any]]:
    """30 Live Photo pairs (one ``ContentIdentifier`` in the still's Apple maker note and the clip's ``Keys``) and
    10 stem collisions: a still and a clip of the same stem with different identifiers."""
    ids = live_ids(LIVE_PAIRS + 2 * LIVE_COLLISIONS)
    scratch = root / 'live' / 'partial_note.bin'
    entries = []
    for n in range(LIVE_PAIRS + LIVE_COLLISIONS):
        pair = n < LIVE_PAIRS
        folder = root / 'live' / ('pairs' if pair else 'collisions')
        folder.mkdir(parents=True, exist_ok=True)
        stem = f'IMG_{n + 1:04d}'
        still_id = ids[n] if pair else ids[LIVE_PAIRS + 2 * (n - LIVE_PAIRS)]
        clip_id = ids[n] if pair else collision_clip_id(ids, n)
        still_path, clip_path = folder / f'{stem}.JPG', folder / f'{stem}.MOV'
        still_path.write_bytes((root / stills[n]['path']).read_bytes())
        clip_path.write_bytes((root / clips[n]['path']).read_bytes())
        scratch.write_bytes(apple_makernote(still_id))
        run_exiftool(exiftool_still_args(exiftool, str(still_path), str(scratch)))
        run_exiftool(exiftool_clip_args(exiftool, str(clip_path), clip_id))
        group = {'live_group': stem, 'stem_collision': not pair}
        entries.append(
            _file_entry(
                root,
                still_path,
                f'l_{stem}_still',
                'live_still',
                [stills[n]],
                content_identifier=still_id,
                **group,
            )
        )
        entries.append(
            _file_entry(
                root,
                clip_path,
                f'l_{stem}_clip',
                'live_clip',
                [clips[n]],
                content_identifier=clip_id,
                **group,
            )
        )
    scratch.unlink(missing_ok=True)
    return entries


def collision_clip_id(ids: list[str], n: int) -> str:
    """The clip identifier of stem collision ``n`` (the one after the still's)."""
    return ids[LIVE_PAIRS + 2 * (n - LIVE_PAIRS) + 1]


def build_live_motion(
    root: Path, doc: dict[str, Any], exiftool: str, ffmpeg: str
) -> list[dict[str, Any]]:
    files = doc['files']
    stills = sorted((e for e in files if e['kind'] == 'still'), key=lambda e: e['path'])
    need = len(motion_plan()) + LIVE_PAIRS + LIVE_COLLISIONS
    if len(stills) < need:
        raise FetchError(
            f'the motion and Live files need {need} Commons stills, the manifest has {len(stills)}'
        )
    motion = sorted(
        (e for e in files if e.get('derive', {}).get('op') == 'motion_clip'), key=lambda e: e['id']
    )
    live = sorted(
        (e for e in files if e.get('derive', {}).get('op') == 'live_clip'), key=lambda e: e['id']
    )
    entries = build_android(root, stills[: len(motion_plan())], motion)
    live_entries = build_live(root, stills[len(motion_plan()) :], live, exiftool)
    for entry in live_entries:
        if entry['kind'] == 'live_clip':
            entry['facts'] = probe_facts(ffmpeg, root / entry['path'])
    return [*entries, *live_entries]


def run_exiftool(args: list[str]) -> None:
    done = run_tool(args, EXIFTOOL_TIMEOUT_S)
    if done.returncode != 0:
        raise FetchError(f'exiftool failed: {done.stderr[-300:]}')


# --- judged truth -------------------------------------------------------------------------------------------

TRUTH_INTERVAL_S: Final = 2.0
TRUTH_FRAME_WIDTH: Final = 640
TRUTH_SOURCES: Final = frozenset({'commons', 'tos', 'sintel', 'netflix'})
TRUTH_SCHEMA: Final = 1
MIN_MOMENT_QUERIES: Final = 60
LABEL_VOCAB: Final = (
    'dog', 'cat', 'horse', 'bird', 'animal', 'child', 'baby', 'adult', 'crowd', 'beach', 'sea', 'pool', 'swimming',
    'concert', 'stage', 'music', 'instrument', 'festival', 'parade', 'fireworks', 'night', 'christmas', 'tree',
    'market', 'street', 'city', 'football', 'ball', 'sport', 'snow', 'ski', 'walking', 'running', 'indoor',
    'outdoor', 'car', 'water', 'sand', 'grass',
)  # fmt: skip
CATEGORY_QUERIES: Final[dict[str, tuple[tuple[str, tuple[str, ...]], ...]]] = {
    'Videos of children': (('children playing outdoors', ('child', 'outdoor')), ('a child running', ('child', 'running')), ('kids in a park', ('child', 'grass'))),
    'Videos of babies': (('a baby indoors', ('baby', 'indoor')), ('a baby with an adult', ('baby', 'adult')), ('a baby outdoors', ('baby', 'outdoor'))),
    'Videos of dogs': (('a dog running on a beach', ('dog', 'beach', 'running')), ('a dog on grass', ('dog', 'grass')), ('a dog and a child', ('dog', 'child'))),
    'Videos of cats': (('a cat indoors', ('cat', 'indoor')), ('a cat outdoors', ('cat', 'outdoor')), ('a cat and an adult', ('cat', 'adult'))),
    'Videos of horses': (('a horse in a field', ('horse', 'grass')), ('a person riding a horse', ('horse', 'adult')), ('a horse running', ('horse', 'running'))),
    'Videos of animals': (('birds on the water', ('bird', 'water')), ('an animal in the grass', ('animal', 'grass')), ('an animal at night', ('animal', 'night'))),
    'Videos of beaches': (('waves on a beach', ('beach', 'sea')), ('people on the sand', ('sand', 'adult')), ('a crowded beach', ('beach', 'crowd'))),
    'Videos of swimming': (('people swimming in a pool', ('swimming', 'pool')), ('swimming in the sea', ('swimming', 'sea')), ('a child in the water', ('child', 'water'))),
    'Videos of concerts': (('a concert on a stage', ('concert', 'stage')), ('a crowd at a concert', ('crowd', 'concert')), ('a band playing at night', ('music', 'night'))),
    'Videos of music': (('someone playing an instrument', ('instrument', 'adult')), ('music on a stage', ('music', 'stage')), ('a street musician', ('music', 'street'))),
    'Videos of festivals': (('a festival crowd', ('festival', 'crowd')), ('a festival at night', ('festival', 'night')), ('a street festival', ('festival', 'street'))),
    'Videos of parades': (('a parade in the street', ('parade', 'street')), ('a parade crowd', ('parade', 'crowd')), ('a marching band', ('parade', 'music'))),
    'Videos of fireworks': (('fireworks at night', ('fireworks', 'night')), ('fireworks over a city', ('fireworks', 'city')), ('fireworks and a crowd', ('fireworks', 'crowd'))),
    'Videos of Christmas': (('a christmas market', ('christmas', 'market')), ('christmas lights at night', ('christmas', 'night')), ('a christmas tree', ('christmas', 'tree'))),
    'Videos of association football': (('a football match', ('football', 'ball')), ('football players running', ('football', 'running')), ('a football crowd', ('football', 'crowd'))),
    'Videos of sports': (('people playing sport outdoors', ('sport', 'outdoor')), ('a ball game', ('sport', 'ball')), ('a crowd at a sport', ('sport', 'crowd'))),
    'Videos of skiing': (('skiing on snow', ('ski', 'snow')), ('a skier on a slope', ('ski', 'outdoor')), ('snow and people', ('snow', 'adult'))),
    'Videos of people': (('an adult talking indoors', ('adult', 'indoor')), ('people in the street', ('adult', 'street')), ('a group of people', ('crowd', 'adult'))),
    'Videos of people walking': (('people walking in a city', ('walking', 'city')), ('a person walking outdoors', ('walking', 'outdoor')), ('walking on the street', ('walking', 'street'))),
    'Videos of markets': (('a busy market', ('market', 'crowd')), ('people shopping at a market', ('market', 'adult')), ('a street market', ('market', 'street'))),
    'Videos of cities': (('a city street with cars', ('city', 'car')), ('a city at night', ('city', 'night')), ('people in a city', ('city', 'adult'))),
}  # fmt: skip


def build_moment_queries() -> list[dict[str, Any]]:
    """The moment queries, written from the clips' categories before any run reads them (card step 5)."""
    return [
        {'query_id': f'q{n:03d}', 'text': text, 'category': category, 'labels': list(labels)}
        for n, (category, text, labels) in enumerate(
            ((c, t, lb) for c, rows in CATEGORY_QUERIES.items() for t, lb in rows), start=1
        )
    ]


def frame_args(src: str, pattern: str) -> list[str]:
    """One JPEG every ``TRUTH_INTERVAL_S`` seconds by the ffmpeg CLI; frame ``n`` (from 1) is at ``(n - 1) * 2`` s."""
    vf = f'fps=1/{TRUTH_INTERVAL_S:g},scale={TRUTH_FRAME_WIDTH}:-2'
    return [*BASE, '-i', src, '-an', '-vf', vf, '-q:v', '4', pattern]


def truth_subjects(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The files that get judged: originals of the sources whose licence lets them carry truth."""
    return sorted(
        (
            e
            for e in files
            if e['kind'] == 'source' and e['source_id'] in TRUTH_SOURCES and e['truth_ok']
        ),
        key=lambda e: e['id'],
    )


def sheet_for(
    subject: dict[str, Any], frame_names: list[str], cast: list[str] | None = None
) -> dict[str, Any]:
    """The judging sheet of one clip: the frames in order with their times and the closed answer vocabulary."""
    return {
        'schema': TRUTH_SCHEMA, 'subject': subject['id'], 'source_id': subject['source_id'],
        'interval_s': TRUTH_INTERVAL_S, 'vocabulary': list(LABEL_VOCAB), 'cast': cast or [],
        'frames': [{'t_s': i * TRUTH_INTERVAL_S, 'file': n} for i, n in enumerate(frame_names)],
        'protocol': (
            'Per frame: labels (from the vocabulary only), people (labels A, B, ... for the same person across '
            'frames of this clip, or a cast name from cast.json when a film has one; never a name you cannot '
            'read from the picture), text (strings visible, as written). Two judges answer; the adjudicator '
            'settles the frames they disagree on; what is still open is left open.'
        ),
    }  # fmt: skip


def answer_errors(doc: dict[str, Any], sheet: dict[str, Any]) -> list[str]:
    """Problems of one judge's answer against its sheet (every frame once, vocabulary only)."""
    errors = []
    if doc.get('schema') != TRUTH_SCHEMA or doc.get('subject') != sheet['subject']:
        errors.append('schema or subject differs from the sheet')
    times = [f.get('t_s') for f in doc.get('frames', [])]
    if times != [f['t_s'] for f in sheet['frames']]:
        errors.append('the answer does not cover the sheet frames in order')
    for frame in doc.get('frames', []):
        extra = set(frame.get('labels', [])) - set(LABEL_VOCAB)
        if extra:
            errors.append(
                f'frame {frame.get("t_s")}: labels outside the vocabulary {sorted(extra)}'
            )
        if not all(isinstance(frame.get(k, []), list) for k in ('labels', 'people', 'text')):
            errors.append(f'frame {frame.get("t_s")}: labels, people and text must be lists')
    return errors


def _frame_key(frame: dict[str, Any]) -> tuple[frozenset[str], ...]:
    return tuple(frozenset(frame.get(k, [])) for k in ('labels', 'people', 'text'))


def fold_judges(
    first: dict[str, Any], second: dict[str, Any], adjudicated: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Per frame: ``confirmed`` when the two judges agree, ``adjudicated`` when the third reader settled it,
    otherwise ``open`` (kept, never used for a bar). The protocol of the chapter 7 judged truth."""
    third = {f['t_s']: f for f in (adjudicated or {}).get('frames', [])}
    out = []
    for a, b in zip(first['frames'], second['frames'], strict=True):
        frame, status = a, 'confirmed'
        if _frame_key(a) != _frame_key(b):
            frame, status = (third[a['t_s']], 'adjudicated') if a['t_s'] in third else (a, 'open')
        out.append({
            'status': status, 't_s': a['t_s'], 'labels': sorted(frame.get('labels', [])),
            'people': sorted(frame.get('people', [])), 'text': sorted(frame.get('text', [])),
        })  # fmt: skip
    return out


def spans_of(frames: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """``{value, start_s, end_s}`` runs of consecutive settled frames that hold ``value`` under ``key``."""
    runs: dict[str, list[list[float]]] = {}
    for frame in frames:
        if frame['status'] == 'open':
            continue
        for value in frame[key]:
            spans = runs.setdefault(value, [])
            if spans and frame['t_s'] - spans[-1][1] <= TRUTH_INTERVAL_S * 1.01:
                spans[-1][1] = frame['t_s']
            else:
                spans.append([frame['t_s'], frame['t_s']])
    return [
        {'value': v, 'start_s': s, 'end_s': e + TRUTH_INTERVAL_S}
        for v, spans in sorted(runs.items())
        for s, e in spans
    ]


def same_person_pairs(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pairs of frame times that show the same person label (the truth when no name can be given)."""
    seen: dict[str, float] = {}
    pairs: list[dict[str, Any]] = []
    for frame in frames:
        if frame['status'] == 'open':
            continue
        pairs += [
            {'person': label, 'a_s': seen[label], 'b_s': frame['t_s']}
            for label in frame['people']
            if label in seen
        ]
        seen.update(dict.fromkeys(frame['people'], frame['t_s']))
    return pairs


def truth_doc(subject: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'schema': TRUTH_SCHEMA, 'subject': subject, 'interval_s': TRUTH_INTERVAL_S, 'frames': frames,
        'open_frames': sum(1 for f in frames if f['status'] == 'open'),
        'label_spans': spans_of(frames, 'labels'), 'people_spans': spans_of(frames, 'people'),
        'text_spans': spans_of(frames, 'text'), 'same_person_pairs': same_person_pairs(frames),
    }  # fmt: skip


def truth_errors(doc: dict[str, Any]) -> list[str]:
    """The truth folder schema: one document per judged clip."""
    required = ('schema', 'subject', 'interval_s', 'frames', 'open_frames', 'label_spans', 'people_spans',
                'text_spans', 'same_person_pairs')  # fmt: skip
    errors = [f'truth lacks {k}' for k in required if k not in doc]
    errors += [
        f'frame {f.get("t_s")}: unknown status {f.get("status")!r}'
        for f in doc.get('frames', [])
        if f.get('status') not in {'confirmed', 'adjudicated', 'open'}
    ]
    spans = [*doc.get('label_spans', []), *doc.get('people_spans', []), *doc.get('text_spans', [])]
    errors += [
        f'span {s} is not a forward interval' for s in spans if not s['end_s'] > s['start_s'] >= 0
    ]
    return errors


def moment_truth(queries: list[dict[str, Any]], truths: list[dict[str, Any]]) -> dict[str, Any]:
    """Per query the spans of the clips whose settled frames hold every label of the query."""
    out = []
    for q in queries:
        spans = []
        for t in truths:
            hits = [
                {'status': f['status'], 't_s': f['t_s'], 'labels': ['hit']}
                for f in t['frames']
                if f['status'] != 'open' and set(q['labels']) <= set(f['labels'])
            ]
            spans += [
                {'subject': t['subject'], 'start_s': run['start_s'], 'end_s': run['end_s']}
                for run in spans_of(hits, 'labels')
            ]
        out.append(
            {'query_id': q['query_id'], 'text': q['text'], 'labels': q['labels'], 'spans': spans}
        )
    return {'schema': TRUTH_SCHEMA, 'queries': out}


# --- the truth commands -------------------------------------------------------------------------------------


def read_json(path: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    return loaded


def cmd_truth_prepare(args: argparse.Namespace) -> int:
    """Frames every 2 s by the ffmpeg CLI and one judging sheet per clip; no picture is opened here."""
    doc = load_manifest(args.manifest)
    root: Path = args.data_root
    doc['moment_queries'] = build_moment_queries()
    for subject in truth_subjects(doc['files']):
        folder = root / 'truth' / 'frames' / subject['id']
        folder.mkdir(parents=True, exist_ok=True)
        if not any(folder.glob('*.jpg')):
            run_ffmpeg(
                args.ffmpeg, frame_args(str(root / subject['path']), str(folder / '%05d.jpg'))
            )
        cast_file = root / 'truth' / 'cast' / f'{subject["id"]}.json'
        cast = read_json(cast_file).get('cast', []) if cast_file.is_file() else None
        sheet = sheet_for(subject, sorted(p.name for p in folder.glob('*.jpg')), cast)
        write_json(root / 'truth' / 'sheets' / f'{subject["id"]}.json', sheet)
    save_manifest(args.manifest, doc)
    print(f'{len(doc["moment_queries"])} moment queries pinned in the manifest', flush=True)
    return 0


def cmd_truth_collect(args: argparse.Namespace) -> int:
    """Fold the judges' answers (two judges, an optional adjudicator) into the truth files and the moment spans."""
    doc = load_manifest(args.manifest)
    root: Path = args.data_root
    truths, unjudged, problems = [], 0, []
    for sheet_path in sorted((root / 'truth' / 'sheets').glob('*.json')):
        sheet = read_json(sheet_path)
        answers = root / 'truth' / 'answers'
        first, second, third = (
            answers / f'{sheet["subject"]}.{j}.json' for j in ('judge_a', 'judge_b', 'adjudicated')
        )
        if not (first.is_file() and second.is_file()):
            unjudged += 1
            continue
        a, b = read_json(first), read_json(second)
        c = read_json(third) if third.is_file() else None
        found = [
            f'{sheet["subject"]}: {e}'
            for d in (a, b, *([c] if c else []))
            for e in answer_errors(d, sheet)
        ]
        problems += found
        if not found:
            truths.append(truth_doc(sheet['subject'], fold_judges(a, b, c)))
    problems += [f'{t["subject"]}: {e}' for t in truths for e in truth_errors(t)]
    if problems:
        raise FetchError("the judges' answers are not valid: " + '; '.join(problems[:5]))
    files = {}
    for t in truths:
        path = root / 'truth' / f'{t["subject"]}.json'
        write_json(path, t)
        files[path.relative_to(root).as_posix()] = sha256_file(path)
    moments = root / 'truth' / 'moment_truth.json'
    write_json(moments, moment_truth(doc.get('moment_queries') or build_moment_queries(), truths))
    files[moments.relative_to(root).as_posix()] = sha256_file(moments)
    doc['truth'] = {
        'judged': len(truths), 'unjudged': unjudged, 'open_frames': sum(t['open_frames'] for t in truths),
        'files': files,
    }  # fmt: skip
    save_manifest(args.manifest, doc)
    print(
        f'{len(truths)} clips judged, {unjudged} without both judges, {doc["truth"]["open_frames"]} open frames'
    )
    return 0


# --- command line -------------------------------------------------------------------------------------------


def env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def require_root(args: argparse.Namespace) -> None:
    """Fail closed: the data folder is named by the caller; no host path is written in the tree."""
    if args.data_root is None:
        raise FetchError(f'name the data folder with --data-root or ${DATA_ROOT_ENV}')
    if args.fetch and args.existing_root is None and not args.plan_only:
        raise FetchError(
            f'name the folder of the old public clips with --existing-root or ${EXISTING_ROOT_ENV}'
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ('fetch', 'derive', 'verify', 'truth-prepare', 'truth-collect'):
        action.add_argument(f'--{name}', action='store_true')
    action.add_argument(
        '--sample-to', type=Path, metavar='DIR', help='copy the decode-timing sample to DIR'
    )
    parser.add_argument(
        '--data-root', type=Path, default=env_path(DATA_ROOT_ENV),
        help=f'the data folder, never in git (default: ${DATA_ROOT_ENV})',
    )  # fmt: skip
    parser.add_argument(
        '--existing-root', type=Path, default=env_path(EXISTING_ROOT_ENV),
        help=f'the folder holding the old public clips (default: ${EXISTING_ROOT_ENV})',
    )  # fmt: skip
    parser.add_argument('--manifest', type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        '--max-bytes', type=parse_size, default=DEFAULT_MAX_BYTES, help='fetch budget, e.g. 30G'
    )
    parser.add_argument('--sample-max-bytes', type=parse_size, default=DEFAULT_SAMPLE_BYTES)
    parser.add_argument(
        '--plan-only', action='store_true', help='print the plan and its total, download nothing'
    )
    parser.add_argument(
        '--ffmpeg', default=DEFAULT_FFMPEG, help='the product ffmpeg (jellyfin-ffmpeg)'
    )
    parser.add_argument('--exiftool', default='exiftool', help='derive: the ExifTool program')
    parser.add_argument('--threads', type=int, default=4, help='derive: ffmpeg threads per job')
    parser.add_argument('--jobs', type=int, default=2, help='derive: jobs at once')
    parser.add_argument(
        '--font', default=DEFAULT_FONT, help='derive: font of the burned-in strings'
    )
    parser.add_argument('--override-url', action='append', default=[], metavar='ID=URL')
    parser.add_argument(
        '--stage',
        choices=('fetch', 'all'),
        default='all',
        help='verify: how much of the card to check',
    )
    parser.add_argument('--quick', action='store_true', help='verify: sizes only, no SHA-256')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_root(args)
        if args.fetch:
            return cmd_fetch(args)
        if args.derive:
            return cmd_derive(args)
        if args.truth_prepare:
            return cmd_truth_prepare(args)
        if args.truth_collect:
            return cmd_truth_collect(args)
        if args.sample_to is not None:
            doc = load_manifest(args.manifest)
            for path in copy_sample(args.data_root, args.sample_to, doc, args.sample_max_bytes):
                print(path)
            return 0
        return cmd_verify(args)
    except (FetchError, MissingUpstreamError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
