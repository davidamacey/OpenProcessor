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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, get_args


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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
        Source('set_v', 'derived or crafted by this script', 'scripts/datasets/video_set_v.py', 'CC-BY-SA-4.0',
               'derived'),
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
        if m.group('colour') and '/' in m.group('colour'):
            facts['transfer'] = m.group('colour').rsplit('/', 1)[1]
        if (f := re.search(r'([\d.]+) fps', text[m.end() :])) is not None:
            facts['fps'] = float(f.group(1))
        if (r := re.search(r'rotation of (-?[\d.]+) degrees', text)) is not None:
            facts['rotation_deg'] = float(r.group(1))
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

STILLS_NEEDED: Final = 70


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
    errors = verify(doc, args.data_root, quick=args.quick) + coverage_errors(doc)
    for line in errors:
        print(f'FAIL {line}')
    print(f'{len(doc["files"])} files, {len(errors)} problems')
    return 1 if errors else 0


def coverage_errors(doc: dict[str, Any]) -> list[str]:
    commons = [e for e in doc['files'] if e['source_id'] == 'commons' and e['kind'] == 'source']
    return (
        [f'only {len(commons)} Commons clips, {MIN_COMMONS_CLIPS} are needed']
        if len(commons) < MIN_COMMONS_CLIPS
        else []
    )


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
    for name in ('fetch', 'verify'):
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
    parser.add_argument('--override-url', action='append', default=[], metavar='ID=URL')
    parser.add_argument('--quick', action='store_true', help='verify: sizes only, no SHA-256')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_root(args)
        if args.fetch:
            return cmd_fetch(args)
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
