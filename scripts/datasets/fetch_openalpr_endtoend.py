#!/usr/bin/env python3
"""Fetch the ``endtoend`` folder of the OpenALPR benchmark (plate photos with the plate text).

Source: https://github.com/openalpr/benchmarks (AGPL-3.0 repository; the terms of the images are
not stated, so the set is local only: only counts and rates leave it, never a picture). The
folders ``br``, ``eu`` and ``us`` hold ``<name>.jpg`` with ``<name>.txt`` beside it; each text line
is ``<image file>\\t<x>\\t<y>\\t<w>\\t<h>\\t<plate text>``. ``usimages`` holds PNG files without a
text file and is not used.

The first run lists the folder at the current commit, downloads the files and writes the pin
(``--manifest``: path, URL at that commit, SHA-256, bytes); a later run downloads exactly the pinned
files and checks every SHA-256.

    fetch_openalpr_endtoend.py --out DIR --manifest PIN.json [--limit 50]

``--limit`` takes the first N pairs (a dry run); it never writes the pin.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import (
    USER_AGENT,
    FetchError,
    download,
    load_pinned_manifest,
    sha256_file,
    write_json,
)


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_openalpr_endtoend')

REPO = 'openalpr/benchmarks'
FOLDER = 'endtoend'
COUNTRIES = ('br', 'eu', 'us')
LICENCE = 'AGPL-3.0 repository; image terms not stated; local only, numbers only'


def get_json(url: str) -> Any:
    """GET ``url`` as JSON (GitHub REST API, https://docs.github.com/rest/git/trees)."""
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:  # nosec B310  fixed https GitHub API URL
        return json.load(resp)


def download_pinned(
    entries: list[dict[str, Any]], out: Path, manifest: Path | None, *, pinned: bool
) -> list[dict[str, Any]]:
    """Download every ``{path, url}`` entry under ``out``.

    With ``pinned`` the entries carry ``sha256`` and each file is checked against it. Without it the
    hash is computed after the download and the pin is written to ``manifest`` (when given).
    """
    done = []
    for entry in entries:
        dest = out / entry['path']
        download(entry['url'], dest, expected_sha256=entry.get('sha256') if pinned else None)
        done.append(
            {**entry, 'sha256': sha256_file(dest), 'bytes': dest.stat().st_size}
            if not pinned
            else entry
        )
    if not pinned and manifest is not None:
        write_json(manifest, done)
    return done


def require_licence(licence: str) -> str:
    """``licence`` when it names a licence or terms; the register refuses a row without one.

    Raises:
        FetchError: the licence field is empty.
    """
    if not licence.strip():
        raise FetchError('refusing to register a set with an empty licence field')
    return licence.strip()


def pair_files(paths: list[str]) -> list[tuple[str, str]]:
    """``(image, text)`` path pairs of the ``endtoend`` countries, sorted.

    Raises:
        FetchError: an image has no text file beside it (the message names the missing file).
    """
    names = set(paths)
    pairs = []
    for path in sorted(paths):
        parts = path.split('/')
        if len(parts) != 3 or parts[0] != FOLDER or parts[1] not in COUNTRIES:
            continue
        if not path.endswith('.jpg'):
            continue
        text = path[: -len('.jpg')] + '.txt'
        if text not in names:
            raise FetchError(f'{path}: the text file {text} is missing')
        pairs.append((path, text))
    return pairs


def read_plate_file(text: str, name: str) -> list[str]:
    """The plate texts of one text file: the last tab-separated field of every non-empty line.

    Raises:
        FetchError: a line has fewer than six fields or an empty plate text (the message names
            ``name``).
    """
    plates = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.rstrip('\n').split('\t')
        if len(fields) < 6 or not fields[-1].strip():
            raise FetchError(f'{name}: line {number} has no plate text')
        plates.append(fields[-1].strip())
    return plates


def summarise(out: Path, pairs: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """Images and plate texts per country folder (numbers only)."""
    images: Counter[str] = Counter()
    plates: Counter[str] = Counter()
    for image, text in pairs:
        country = image.split('/')[1]
        images[country] += 1
        plates[country] += len(read_plate_file((out / text).read_text(encoding='utf-8'), text))
    return {c: {'images': images[c], 'plates': plates[c]} for c in sorted(images)}


def run(args: argparse.Namespace) -> dict[str, dict[str, int]]:
    pin = load_pinned_manifest(args.manifest)
    if pin is not None and args.limit is None:
        entries = pin
        pinned = True
    else:
        tree = get_json(f'https://api.github.com/repos/{REPO}/git/trees/HEAD?recursive=1')
        if tree.get('truncated'):
            raise FetchError('the GitHub tree answer is truncated')
        commit = get_json(f'https://api.github.com/repos/{REPO}/commits/HEAD')['sha']
        paths = [t['path'] for t in tree['tree'] if t['type'] == 'blob']
        pairs = pair_files(paths)[: args.limit]
        entries = [
            {'path': p, 'url': f'https://raw.githubusercontent.com/{REPO}/{commit}/{p}'}
            for pair in pairs
            for p in pair
        ]
        pinned = False
    done = download_pinned(
        entries, args.out, None if args.limit is not None else args.manifest, pinned=pinned
    )
    pairs = pair_files([e['path'] for e in done])
    return summarise(args.out, pairs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=None, help='dry run: first N pairs')
    summary = run(parser.parse_args(argv))
    print(json.dumps({'sets': summary, 'licence': require_licence(LICENCE)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
