#!/usr/bin/env python3
"""Fill an Immich bench library with the kit's ``immich`` set: its photos, favourites, descriptions, capture
times, locations and albums (lane EK9). Read by the import row (``--row imports --import-kind immich``).

    python scripts/bench/immich_seed_library.py --base-url http://localhost:2283/api \
        --key-file <file holding one API key> --work <kit work folder>

Calls (Immich v3.4.2 OpenAPI file, https://raw.githubusercontent.com/immich-app/immich/v3.4.2/open-api/
immich-openapi-specs.json): ``POST /assets`` (multipart ``assetData``, ``fileCreatedAt``, ``fileModifiedAt``,
``filename``), ``PUT /assets/{id}`` (``description``, ``isFavorite``, ``dateTimeOriginal``, ``latitude``,
``longitude``), ``POST /albums`` (``albumName``, ``assetIds``), key in the ``x-api-key`` header. The key is read
from a file and is never printed or put in a URL. A photo Immich already holds (``status`` ``duplicate``) is
updated in place, so a second run changes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx


TIMEOUT_SECONDS = 120.0
SET_NAME = 'immich'


def read_key(path: Path) -> str:
    key = path.read_text().strip()
    if not key:
        raise SystemExit(f'the key file {path} is empty')
    return key


def iso(taken_local: str) -> str:
    return f'{taken_local}.000Z'


def update_body(truth: dict[str, Any]) -> dict[str, Any]:
    """The ``PUT /assets/{id}`` body: only the fields the truth states."""
    body: dict[str, Any] = {
        'isFavorite': truth['favourite'],
        'dateTimeOriginal': iso(truth['taken_local']),
    }
    if truth['description'] is not None:
        body['description'] = truth['description']
    if truth['latitude'] is not None:
        body.update(latitude=truth['latitude'], longitude=truth['longitude'])
    return body


def seed(client: httpx.Client, work: Path) -> dict[str, int]:
    """Upload every photo of the set, set its fields and make the albums; the counts."""
    manifest = json.loads((work / SET_NAME / 'manifest.json').read_text())
    items: dict[str, dict[str, Any]] = manifest['truth']['items']
    ids: dict[str, str] = {}
    for name, truth in sorted(items.items()):
        stamp = iso(truth['taken_local'])
        with (work / SET_NAME / 'photos' / name).open('rb') as handle:
            reply = client.post(
                '/assets',
                data={'fileCreatedAt': stamp, 'fileModifiedAt': stamp, 'filename': name},
                files={'assetData': (name, handle, 'image/jpeg')},
            )
        reply.raise_for_status()
        ids[name] = reply.json()['id']
        client.put(f'/assets/{ids[name]}', json=update_body(truth)).raise_for_status()
    albums: dict[str, list[str]] = {}
    for name, truth in items.items():
        for album in truth['albums']:
            albums.setdefault(album, []).append(ids[name])
    for album, members in sorted(albums.items()):
        client.post(
            '/albums', json={'albumName': album, 'assetIds': sorted(members)}
        ).raise_for_status()
    return {'photos': len(ids), 'albums': len(albums)}


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--base-url', required=True, help='the Immich API root, ending in /api')
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args(argv)
    headers = {'x-api-key': read_key(args.key_file), 'Accept': 'application/json'}
    with httpx.Client(
        base_url=args.base_url, headers=headers, timeout=TIMEOUT_SECONDS, transport=transport
    ) as client:
        print(json.dumps(seed(client, args.work)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
