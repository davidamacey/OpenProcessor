#!/usr/bin/env python3
"""Fetch the metadata test set (phase P2a-0): real camera files with a licence per file.

Local only (the folder given with ``--out``); files are never committed. Every
file gets a row in ``MANIFEST.json``: path, bytes, SHA-256, source, licence, licence URL, URL.

Sources (``--source``):

* ``pixls``: camera RAW samples of https://raw.pixls.us (listing: its ``json/getrepository.php?set=all``).
  The site's rule is that uploaders release a file under CC0; the listing carries a licence per file
  (CC0 for most, CC BY-NC-SA 4.0 for the rest) and each row records the one the listing gives. The
  smallest file of every camera model first, then the smallest remaining files, up to ``--limit``;
  one request per ``PIXLS_DELAY_S`` seconds, the User-Agent names the project.
* ``gpmf``: sample MP4 files with GPMF GPS from https://github.com/gopro/gpmf-parser (the repository
  licence is read from the GitHub API at fetch time and written to every row).
* ``commons``: geotagged originals from Wikimedia Commons through the existing
  ``fetch_geotagged_commons`` (per-file CC licence, kept from its pin).
* ``extra``: video files listed in ``--extra-manifest`` (JSON list of ``{url, name, licence,
  licence_url}``). A row without a licence is refused: unlicensed drone, dashcam and phone files
  are the owner's own files and are placed by hand, never fetched.

``--list-only`` prints the candidate list and downloads nothing. ``check`` reads the folder with
ExifTool and fails when it holds fewer than ``--min-files`` files or ``--min-models`` camera models
(the card's stop condition).

    fetch_metadata_testset.py fetch --source pixls --out DIR --list-only
    fetch_metadata_testset.py fetch --source pixls --out DIR --limit 1950
    fetch_metadata_testset.py check --out DIR
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess  # nosec B404  fixed argv, no shell
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from scripts.datasets._common import (
    USER_AGENT,
    FetchError,
    MissingUpstreamError,
    download,
    require_basename,
    sha256_file,
    write_json,
)


logger = logging.getLogger('datasets.metadata_testset')

PIXLS_LISTING = 'https://raw.pixls.us/json/getrepository.php?set=all'
PIXLS_DELAY_S = 1.0
GPMF_CONTENTS_API = 'https://api.github.com/repos/gopro/gpmf-parser/contents/samples'
GPMF_REPO_API = 'https://api.github.com/repos/gopro/gpmf-parser'
VIDEO_EXT = ('.mp4', '.mov')
HTTP_TIMEOUT_S = 60
EXIFTOOL_TIMEOUT_S = 900
_HREF = re.compile(r"href='([^']+)'")
_SIZE = re.compile(r'\(([\d.]+)\s*(KB|MB|GB)\)', re.IGNORECASE)
_SHA = re.compile(r'\b([0-9a-f]{64})\b')
_SIZE_MB = {'kb': 1e-3, 'mb': 1.0, 'gb': 1e3}
_LICENCE_NAMES = {
    'publicdomain/zero/1.0': 'CC0-1.0',
    'licenses/by-nc-sa/4.0': 'CC-BY-NC-SA-4.0',
}


def http_text(url: str) -> str:
    if not url.startswith('https://'):
        raise FetchError(f'refusing non-https url {url!r}')
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:  # nosec B310  https only
        return resp.read().decode('utf-8', 'replace')  # type: ignore[no-any-return]


def parse_pixls_listing(text: str) -> list[dict[str, Any]]:
    """Candidate rows of the raw.pixls.us listing JSON; a row with no readable licence is refused.

    Each listing row is ``[make, model, mode, mpix, remark, licence html, date, file html, exif html]``.
    """
    out = []
    for row in json.loads(text)['data']:
        licence_url = _first_href(row[5])
        licence = next((n for k, n in _LICENCE_NAMES.items() if k in licence_url), None)
        file_url = _first_href(row[7])
        size = _SIZE.search(row[7])
        sha = _SHA.search(row[7])
        if licence is None or not file_url or size is None or sha is None:
            raise FetchError(
                f'raw.pixls.us row without a known licence, url, size or sha256: {row[:3]}'
            )
        out.append(
            {
                'url': urllib.parse.quote(file_url, safe=':/'),
                'source': 'raw.pixls.us',
                'licence': licence,
                'licence_url': licence_url.replace('http://', 'https://'),
                'sha256': sha.group(1),
                'size_mb': float(size.group(1)) * _SIZE_MB[size.group(2).lower()],
                'make': row[0],
                'model': row[1],
            }
        )
    return out


def _first_href(html: str) -> str:
    found = _HREF.search(html)
    return found.group(1) if found else ''


def select_pixls(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """The smallest file of every camera model, then the smallest of the rest, ``limit`` in all."""
    by_size = sorted(rows, key=lambda r: (r['size_mb'], r['url']))
    first: dict[tuple[str, str], dict[str, Any]] = {}
    for r in by_size:
        first.setdefault((r['make'], r['model']), r)
    chosen = list(first.values())[:limit]
    taken = {r['url'] for r in chosen}
    chosen += [r for r in by_size if r['url'] not in taken][: max(0, limit - len(chosen))]
    return sorted(chosen, key=lambda r: r['url'])


def candidates_pixls(limit: int) -> list[dict[str, Any]]:
    return select_pixls(parse_pixls_listing(http_text(PIXLS_LISTING)), limit)


def candidates_gpmf() -> list[dict[str, str]]:
    repo = json.loads(http_text(GPMF_REPO_API))
    licence = (repo.get('license') or {}).get('spdx_id') or ''
    if not licence or licence == 'NOASSERTION':
        raise FetchError('gpmf-parser: GitHub reports no licence for the repository; refusing')
    listing = json.loads(http_text(GPMF_CONTENTS_API))
    return [
        {
            'url': item['download_url'],
            'source': 'gpmf-parser',
            'licence': licence,
            'licence_url': 'https://github.com/gopro/gpmf-parser/blob/master/LICENSE',
        }
        for item in listing
        if item.get('type') == 'file'
        and item['name'].lower().endswith(VIDEO_EXT)
        and item.get('download_url')
    ]


def candidates_extra(path: Path) -> list[dict[str, str]]:
    rows = json.loads(path.read_text(encoding='utf-8'))
    for row in rows:
        if not row.get('licence') or not row.get('licence_url') or not row.get('url'):
            raise FetchError(f'extra manifest row without url, licence and licence_url: {row}')
    return [{**r, 'source': 'extra'} for r in rows]


def local_name(cand: dict[str, str]) -> str:
    """``<prefix>__<file>`` so two sources' ``IMG_0001.JPG`` never collide (raw.pixls.us: its file id)."""
    path = Path(urllib.parse.unquote(urllib.parse.urlparse(cand['url']).path))
    name = require_basename(path.name)
    prefix = path.parts[-3] if cand['source'] == 'raw.pixls.us' else cand['source']
    return f'{prefix}__{name}'


def fetch_candidates(cands: list[dict[str, Any]], out: Path) -> list[dict[str, Any]]:
    """Download each candidate; a file the server no longer has is skipped and logged."""
    rows = []
    for cand in cands:
        dest = out / cand['source'] / local_name(cand)
        fresh = not dest.is_file()
        try:
            download(cand['url'], dest, expected_sha256=cand.get('sha256'))
        except MissingUpstreamError as exc:
            logger.warning('skipped: %s', exc)
            continue
        if fresh and cand['source'] == 'raw.pixls.us':
            time.sleep(PIXLS_DELAY_S)
        rows.append(
            {
                **cand,
                'path': dest.relative_to(out).as_posix(),
                'bytes': dest.stat().st_size,
                'sha256': sha256_file(dest),
            }
        )
    return rows


def fetch_commons(out: Path) -> list[dict[str, Any]]:
    """Run the existing Commons fetcher into ``out/commons`` and keep its per-file licence."""
    from scripts.datasets import fetch_geotagged_commons as gc

    images, pin = out / 'commons', out / 'commons_pin.json'
    if gc.main(['--out', str(images), '--manifest', str(pin)]) != 0:
        raise FetchError('fetch_geotagged_commons failed')
    pinned = json.loads(pin.read_text(encoding='utf-8'))
    return [
        {
            'path': f'commons/{r["file_name"]}',
            'bytes': r['bytes'],
            'sha256': r['sha256'],
            'url': r['url'],
            'source': 'commons',
            'licence': r['license'],
            'licence_url': r['license_url'] or r['description_url'],
        }
        for r in pinned['images']
    ]


def merge_manifest(out: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Add ``rows`` to ``MANIFEST.json`` (by path); a run of one source keeps the others."""
    path = out / 'MANIFEST.json'
    old = json.loads(path.read_text(encoding='utf-8'))['files'] if path.is_file() else []
    by_path = {r['path']: r for r in old}
    by_path.update({r['path']: r for r in rows})
    manifest = {'schema': 1, 'files': [by_path[k] for k in sorted(by_path)]}
    write_json(path, manifest)
    return manifest


def exiftool_models(out: Path) -> tuple[int, int]:
    """(files, distinct make+model pairs) of the folder, read with ExifTool."""
    proc = subprocess.run(  # nosec B603 B607  fixed argv
        ['exiftool', '-j', '-r', '-Make', '-Model', str(out)],
        capture_output=True,
        text=True,
        timeout=EXIFTOOL_TIMEOUT_S,
        check=False,
    )
    rows = json.loads(proc.stdout) if proc.stdout.strip() else []
    models = {(r.get('Make', ''), r['Model']) for r in rows if r.get('Model')}
    return len(rows), len(models)


def check(out: Path, min_files: int, min_models: int) -> int:
    files, models = exiftool_models(out)
    print(json.dumps({'files': files, 'models': models}))
    if files < min_files or models < min_models:
        logger.error(
            'below the bar: %d files (need %d), %d models (need %d): stop and report',
            files,
            min_files,
            models,
            min_models,
        )
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch')
    f.add_argument('--source', choices=['pixls', 'gpmf', 'commons', 'extra'], required=True)
    f.add_argument('--out', type=Path, required=True)
    f.add_argument('--limit', type=int, default=1950)
    f.add_argument('--extra-manifest', type=Path)
    f.add_argument('--list-only', action='store_true')
    c = sub.add_parser('check')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--min-files', type=int, default=2000)
    c.add_argument('--min-models', type=int, default=100)
    return p


def run_fetch(args: argparse.Namespace) -> int:
    if args.source == 'commons':
        if args.list_only:
            raise FetchError(
                '--list-only is not available for commons (the fetcher lists and downloads)'
            )
        rows = fetch_commons(args.out)
    else:
        if args.source == 'pixls':
            cands = candidates_pixls(args.limit)
        elif args.source == 'gpmf':
            cands = candidates_gpmf()
        elif args.extra_manifest:
            cands = candidates_extra(args.extra_manifest)
        else:
            raise FetchError('--source extra needs --extra-manifest')
        if args.list_only:
            print(json.dumps(cands, indent=1))
            return 0
        rows = fetch_candidates(cands, args.out)
    manifest = merge_manifest(args.out, rows)
    logger.info('%d rows added, %d in the manifest', len(rows), len(manifest['files']))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == 'check':
            return check(args.out, args.min_files, args.min_models)
        return run_fetch(args)
    except FetchError as exc:
        logger.error('%s', exc)
        return 1


if __name__ == '__main__':
    sys.exit(main())
