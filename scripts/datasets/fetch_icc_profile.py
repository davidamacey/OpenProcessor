#!/usr/bin/env python3
"""Fetch one open Display P3 colour profile (``DisplayP3-v4.icc``, 480 bytes).

Source: https://github.com/saucecontrol/Compact-ICC-Profiles (CC0-1.0, read from the repository's
licence). The file is taken at one commit, its ICC header is checked (signature ``acsp`` at byte 36,
the size field equals the file size) and its SHA-256 is pinned in ``--manifest``.

    fetch_icc_profile.py --out DIR --manifest PIN.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import FetchError, load_pinned_manifest
from scripts.datasets.fetch_openalpr_endtoend import download_pinned, get_json, require_licence


REPO = 'saucecontrol/Compact-ICC-Profiles'
PROFILE = 'profiles/DisplayP3-v4.icc'
LICENCE = 'CC0-1.0'
ICC_HEADER_BYTES = 128


def check_icc_header(data: bytes) -> None:
    """Refuse bytes that are not an ICC profile (ICC.1 header: size at 0, ``acsp`` at 36).

    Raises:
        FetchError: the header is short, the signature is wrong or the size field is wrong.
    """
    if len(data) < ICC_HEADER_BYTES:
        raise FetchError(f'ICC profile is {len(data)} bytes, shorter than its header')
    if data[36:40] != b'acsp':
        raise FetchError('ICC signature acsp missing at byte 36')
    if int.from_bytes(data[:4], 'big') != len(data):
        raise FetchError('ICC size field differs from the file size')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args(argv)
    pin = load_pinned_manifest(args.manifest)
    if pin is None:
        commit = get_json(f'https://api.github.com/repos/{REPO}/commits/HEAD')['sha']
        url = f'https://raw.githubusercontent.com/{REPO}/{commit}/{PROFILE}'
        pin = [{'path': 'DisplayP3-v4.icc', 'url': url}]
        pinned = False
    else:
        pinned = True
    done = download_pinned(pin, args.out, args.manifest, pinned=pinned)
    check_icc_header((args.out / done[0]['path']).read_bytes())
    print(f'{done[0]["path"]}: {done[0]["bytes"]} bytes, licence {require_licence(LICENCE)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
