"""The documents a deployment needs before the read-only route sweep can open their pages with a real id:
a smart album in the library project; an open-vocab set, an ingest profile and a region profile in the
workspace project.

The round's seed makes them before the browser tiers (`scripts/test/lib/round_seed.py documents`) and the
writes tier makes sure of them through the public API (`live/test_seed_sweep_ids.py`), by name and only when
the name is not there yet, so a run is repeatable and the later read-only sweep (`fixtures/live_routes.py`)
finds a real id on `/library/smart-albums/[id]`, `/settings/open-vocab/[name]`,
`/settings/ingest-profiles/[name]` and `/settings/region-profiles/[name]`. Every request body follows the
request schema of `contracts/openapi/curation.json`; `stubbed/test_live_seeds.py` checks that.
A share link with a custom address is the fifth: its body names one photo of the library, so it is built
from that photo (`share_link_body`) and made by `ensure_share_link`. The names are neutral on purpose: nothing
of a real library or domain.

The region profile is the one the seed activates in the workspace, so the region screens exist and the
verifier has boxes to judge: wheels on vehicles (the public example domain of `examples/region_profiles/
vehicle_wheel.json`) with the general detector instead of the segmenter, which is not installed then. That
detector boxes the vehicle or its neighbours inside a vehicle, never a wheel, so the VLM verifier rejects its
boxes while a wheel is visible: the regions it rejected (`verify_rejected`) are a real verdict.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote


# The detector the profiles name: the shipped COCO detector (the same as the throwaway project of
# `live/test_writes.py`, which the deployment accepts).
SEED_DETECTOR = 'yolov11_small_trt_end2end'
LIST_PAGE_LIMIT = 500  # the smart-album list's maximum page

Get = Callable[[str], Any]
Post = Callable[[str, dict[str, Any]], tuple[int, str]]


@dataclass(frozen=True)
class Seed:
    """One document to make sure exists: where it lives, how to list it and the body that makes it."""

    label: str
    scope: str  # 'library' or 'workspace': the project kind the document belongs to
    list_path: str  # under the project's served prefix
    rows_key: str
    name_key: str
    name: str
    create_path: str
    body: dict[str, Any]
    request_schema: str  # the contract schema the body follows


SMART_ALBUM = Seed(
    label='smart album',
    scope='library',
    list_path='/library/smart_albums',
    rows_key='smart_albums',
    name_key='title',
    name='gate smart album',
    create_path='/library/smart_albums',
    body={
        'title': 'gate smart album',
        'kind': 'smart_album',
        'pinned': False,
        'rule': {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]},
    },
    request_schema='SmartAlbumWrite',
)
OPEN_VOCAB = Seed(
    label='open-vocab set',
    scope='workspace',
    list_path='/open_vocab',
    rows_key='sets',
    name_key='name',
    name='gate-vocab',
    create_path='/open_vocab',
    body={
        'name': 'gate-vocab',
        'description': 'Made by the live writes tier so the route sweep has a set to open.',
        'body': {
            'display_name': 'Gate vocabulary',
            'targets': [{'class_name': 'gate-thing', 'prompt': 'a thing'}],
        },
    },
    request_schema='OpenVocabCreateRequest',
)
INGEST_PROFILE = Seed(
    label='ingest profile',
    scope='workspace',
    list_path='/ingest_profiles',
    rows_key='profiles',
    name_key='name',
    name='gate-ingest',
    create_path='/ingest_profiles',
    body={
        'name': 'gate-ingest',
        'description': 'Made by the round seed so the route sweep has a profile to open.',
        # examples/ingest_profiles/coco80.json: the shipped detector, at its own input size
        'body': {'detectors': [{'model': SEED_DETECTOR, 'version': '1', 'input_size': 640}]},
    },
    request_schema='IngestProfileCreateRequest',
)
REGION_PROFILE = Seed(
    label='region profile',
    scope='workspace',
    list_path='/region_profiles',
    rows_key='profiles',
    name_key='name',
    name='gate-region',
    create_path='/region_profiles',
    body={
        'name': 'gate-region',
        'description': 'Made by the round seed so the region screens and the verifier have work.',
        'body': {
            'detector_model': SEED_DETECTOR,
            'parent_classes': ['car', 'truck', 'bus'],
            'max_regions_per_item': 4,
            'region_class_name': 'wheel',
            'display_name': 'Wheels',
            'display_name_singular': 'Wheel',
            'text_reader': 'none',
            'text_hint_enabled': False,
        },
    },
    request_schema='RegionProfileCreateRequest',
)
SEEDS = (SMART_ALBUM, OPEN_VOCAB, INGEST_PROFILE, REGION_PROFILE)


def existing_names(seed: Seed, prefix: str, get: Get) -> set[str]:
    """Every name the project's list route serves for this kind of document (all pages)."""
    names: set[str] = set()
    cursor: str | None = None
    while True:
        path = f'{prefix}{seed.list_path}'
        if seed.scope == 'library':
            path += f'?limit={LIST_PAGE_LIMIT}'
            if cursor:
                path += f'&cursor={quote(cursor, safe="")}'
        page = get(path)
        names.update(str(row[seed.name_key]) for row in page.get(seed.rows_key) or [])
        cursor = page.get('next_cursor')
        if not cursor:
            return names


def ensure_seed(seed: Seed, prefix: str, get: Get, post: Post) -> bool:
    """Create the document unless a document of that name is already listed; True when it was
    created. A refusal is an error carrying the server's answer, never a silent skip."""
    if seed.name in existing_names(seed, prefix, get):
        return False
    status, text = post(f'{prefix}{seed.create_path}', seed.body)
    if status != 201:
        raise RuntimeError(f'creating the {seed.label} {seed.name!r} answered {status}: {text}')
    return True


SHARE_SLUG = 'gate-share-link'
SHARE_LINKS_PATH = '/library/shares/links'


def share_link_body(image_id: str) -> dict[str, Any]:
    """The request that makes the seed share link: one photo, a custom address (which needs a password,
    here a random one nobody keeps: the sweep only opens the page that asks for it)."""
    return {
        'target': 'photos',
        'image_ids': [image_id],
        'details': 'strip',
        'allow_download': False,
        'allow_upload': False,
        'include_plate_text': False,
        'expires_in_days': 30,
        'title': 'gate share link',
        'slug': SHARE_SLUG,
        'password': secrets.token_urlsafe(16),
    }


def ensure_share_link(prefix: str, image_id: str, get: Get, post: Post) -> bool:
    """Create the seed share link unless a link with its address is listed; True when it was created."""
    links = get(f'{prefix}{SHARE_LINKS_PATH}?limit=100').get('links') or []
    if any(link.get('slug') == SHARE_SLUG for link in links):
        return False
    status, text = post(f'{prefix}{SHARE_LINKS_PATH}', share_link_body(image_id))
    if status != 201:
        raise RuntimeError(f'creating the share link {SHARE_SLUG!r} answered {status}: {text}')
    return True
