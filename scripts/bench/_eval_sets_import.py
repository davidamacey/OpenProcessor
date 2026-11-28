"""The Takeout-shaped folder and the Immich seed set of chapter 9 (lane EK9), over public photos with a truth file.

Both sets carry the same 600 photos and the same truth (capture time, albums, favourite, description, location per
photo), so one row scores either import. The Takeout layout and field names follow note RN9c: ``Takeout/Google
Photos/``, one ``Photos from YYYY`` folder, one folder per album holding a copy of each photo, a metadata file per
photo (``<name>.supplemental-metadata.json``, a few in the older ``<name>.json`` form) with ``title``,
``description``, ``photoTakenTime.timestamp`` and ``creationTime.timestamp`` (Unix seconds in UTC as text),
``geoData`` and ``geoDataExif``, ``favorited`` (only when true), and an album ``metadata.json`` with the title.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_sets_ch9 import DEFAULT_SEED, Source, finish


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from scripts.bench._eval_sets_ch9 import WorkTree

IMPORT_PHOTOS = 600
ALBUM_COUNT = 12
FAVOURITE_SHARE = 0.10
DESCRIBED_SHARE = 0.50
LOCATED_SHARE = 0.40
OLD_NAME_SHARE = 0.05  # sidecars in the older ``<name>.json`` form
FIRST_TAKEN = datetime(2018, 1, 1, 8, 0, 0, tzinfo=UTC)
PLACES = (
    (38.7223, -9.1393), (41.1579, -8.6291), (48.8566, 2.3522), (51.5072, -0.1276), (40.4168, -3.7038),
    (52.5200, 13.4050), (45.4642, 9.1900), (59.3293, 18.0686), (47.3769, 8.5417), (50.0755, 14.4378),
)  # fmt: skip
KIT_SOURCE = Source(
    'kit-generated',
    'https://github.com/davidamacey/OpenProcessor',
    'CC0-1.0 (written by the kit from its own truth file)',
    'metadata files and album folders made from the truth file',
)


def plan_truth(rng: random.Random, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The truth per photo: a capture time (UTC wall clock, no zone), albums, favourite, description, location."""
    albums = [f'Album {i + 1:02d}' for i in range(ALBUM_COUNT)]
    moment = FIRST_TAKEN
    truth: dict[str, dict[str, Any]] = {}
    for name in names:
        moment += timedelta(minutes=rng.randint(30, 60 * 40))
        spot = rng.choice(PLACES) if rng.random() < LOCATED_SHARE else None
        truth[name] = {
            'taken_local': moment.strftime('%Y-%m-%dT%H:%M:%S'),
            'albums': sorted(rng.sample(albums, k=rng.choice((0, 0, 1, 1, 2)))),
            'favourite': rng.random() < FAVOURITE_SHARE,
            'description': f'Kit photo {rng.randrange(10**6):06d}'
            if rng.random() < DESCRIBED_SHARE
            else None,
            'latitude': round(spot[0] + rng.uniform(-0.01, 0.01), 5) if spot else None,
            'longitude': round(spot[1] + rng.uniform(-0.01, 0.01), 5) if spot else None,
        }
    return truth


def takeout_json(name: str, t: dict[str, Any]) -> dict[str, Any]:
    """One photo's metadata file as Takeout writes it (a flag that is not true is absent, as in Takeout)."""
    taken = datetime.strptime(t['taken_local'], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=UTC)
    geo = {'latitude': t['latitude'] or 0.0, 'longitude': t['longitude'] or 0.0, 'altitude': 0.0}
    body: dict[str, Any] = {
        'title': name,
        'description': t['description'] or '',
        'creationTime': {'timestamp': str(int(taken.timestamp()) + 86_400)},
        'photoTakenTime': {'timestamp': str(int(taken.timestamp()))},
        'geoData': geo,
        'geoDataExif': geo,
    }
    if t['favourite']:
        body['favorited'] = True
    return body


def make_takeout(
    tree: WorkTree, photos: Sequence[Path], source: Source, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    if len(photos) < IMPORT_PHOTOS:
        raise SystemExit(f'the takeout set needs {IMPORT_PHOTOS} photos, got {len(photos)}')
    rng = random.Random(seed)
    chosen = sorted(photos)[:IMPORT_PHOTOS]
    truth = plan_truth(rng, [p.name for p in chosen])
    root = ('takeout', 'Takeout', 'Google Photos')
    old_form = {n for n in truth if rng.random() < OLD_NAME_SHARE}
    for photo in chosen:
        t = truth[photo.name]
        folders = [f'Photos from {t["taken_local"][:4]}', *t['albums']]
        sidecar = (
            f'{photo.name}.json'
            if photo.name in old_form
            else f'{photo.name}.supplemental-metadata.json'
        )
        for folder in folders:
            tree.copy(photo, *root, folder, photo.name)
            tree.write(
                json.dumps(takeout_json(photo.name, t), indent=1).encode(), *root, folder, sidecar
            )
    for album in sorted({a for t in truth.values() for a in t['albums']}):
        tree.write(json.dumps({'title': album}).encode(), *root, album, 'metadata.json')
    return finish(
        tree,
        'takeout',
        seed=seed,
        sources=[source, KIT_SOURCE],
        origin={'': source.name, '*.json': KIT_SOURCE.name},
        truth={'items': truth, 'old_form_sidecars': sorted(old_form)},
    )


def make_immich(
    tree: WorkTree, photos: Sequence[Path], source: Source, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    """The same 600 photos and truth as the Takeout set, flat, for ``immich_seed_library.py``."""
    if len(photos) < IMPORT_PHOTOS:
        raise SystemExit(f'the immich set needs {IMPORT_PHOTOS} photos, got {len(photos)}')
    chosen = sorted(photos)[:IMPORT_PHOTOS]
    truth = plan_truth(random.Random(seed), [p.name for p in chosen])
    for photo in chosen:
        tree.copy(photo, 'immich', 'photos', photo.name)
    return finish(
        tree,
        'immich',
        seed=seed,
        sources=[source],
        origin={'': source.name},
        truth={'items': truth},
    )
