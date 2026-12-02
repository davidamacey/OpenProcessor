"""Video set V: constants, licences, the manifest schema, stream facts and manifest entries (see video_set_v.py)."""

from __future__ import annotations

import html
import json
import logging
import re
import subprocess  # nosec B404  fixed argument lists, no shell
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, get_args

from scripts.datasets._common import FetchError, sha256_file, write_json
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


MOTION_GOOD_TOTAL: Final = 30  # ``MOTION_GOOD`` of chapter 9 plus the rest


LIVE_PAIRS: Final = 30


LIVE_COLLISIONS: Final = 10


MOTION_CLIP_S: Final = 3.0
