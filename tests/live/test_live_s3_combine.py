"""Live: a project whose photos came from S3 objects is combined into a new project.

The photos go in through ``/ingest/objects`` (the front fetches each object from the throwaway MinIO
of ``docker/test/compose.s3.yml`` and keeps it in the project's part of the durable store). The
combine asks the front to keep every original again, now under the target project's key
(``combine.storage.place_files``), and the target's ingest checks through the front that each kept
original is in the store (``originals_present``). The assertions read the record and the stores:

- the target holds every source photo, each with the object reference of the version that was
  fetched, and the source is untouched;
- each target photo's original is in the store under the target's own key, named by the SHA-256 of
  its bytes, and is served; the store is a folder, or the bucket ``op-store-test`` when the stack
  carries ``compose.store-s3.yml`` too (tier ``py-live-s3`` does), and the check reads whichever it is;
- the combine writes nothing to the source bucket: it keeps exactly its objects.

Needs ``compose.s3.yml``: marked ``live_s3`` (``_classes.NEEDS_S3_OVERLAY``): tier ``py-live-s3`` runs it on a stack with the overlay, tier ``py-live`` deselects it; it never skips for a missing overlay.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any

import pytest

from . import _bucket, _compose
from ._combine_support import combine, delete_project
from ._ingest_support import count_rows, ingest_project, picture
from ._s3_support import bucket_client, keys_under, put_pictures, reference, stored_references
from .conftest import API_PREFIX, VERIFY_DATA_DIR


pytestmark = pytest.mark.live

COLOURS = ((200, 30, 30), (30, 200, 30), (30, 30, 200))
# The Rust store's name of a kept original (src/domain/storage_keys.py): the project key, then the
# SHA-256 under its first two hex digits.
ORIGINAL_KEY = re.compile(
    r'store/projects/(?P<project>\d+)/originals/(?P<xx>[0-9a-f]{2})/(?P<sha>[0-9a-f]{64})'
)


def _storage_keys(slug: str) -> list[str]:
    out = _compose.psql(
        'SELECT storage_key FROM photos '
        f"WHERE project_id = (SELECT id FROM projects WHERE slug = '{slug}')"
    )
    return sorted(out.splitlines())


def _kept_originals(keys: list[str]) -> tuple[str, set[str]]:
    """The one project key the kept originals ``keys`` sit under, and their SHA-256 values."""
    matches = [ORIGINAL_KEY.fullmatch(k) for k in keys]
    assert all(matches), keys
    found = [m for m in matches if m is not None]
    projects = {m['project'] for m in found}
    assert len(projects) == 1, keys
    assert all(m['xx'] == m['sha'][:2] for m in found), keys
    return projects.pop(), {m['sha'] for m in found}


def _assert_file_in_store(key: str) -> None:
    """The kept original ``key`` (Python's ``store/...`` form) is in the store and its bytes hash to its name."""
    if _bucket.overlays_named():
        data = _bucket.object_bytes(_bucket.store_client(), key.removeprefix('store/'))
    else:
        path = VERIFY_DATA_DIR / key
        assert path.is_file(), f'{key} is not a file of the harness store'
        data = path.read_bytes()
    assert key.rsplit('/', 1)[-1] == hashlib.sha256(data).hexdigest(), key


def test_combine_of_a_project_ingested_from_s3_copies_its_originals_into_the_target(
    api: Any,
) -> None:
    client, name = bucket_client()
    prefix = f's3combine-{uuid.uuid4().hex[:8]}/'
    etags = put_pictures(client, name, prefix, COLOURS)
    objects_before = keys_under(client, name, prefix)
    assert objects_before == set(etags)
    expected_refs = {reference(name, k, e) for k, e in etags.items()}
    expected_shas = {hashlib.sha256(picture(c)).hexdigest() for c in COLOURS}
    target = f's3comb{uuid.uuid4().hex[:6]}'

    with ingest_project(api, 's3cmbsrc') as source:
        ingested = api.post(
            f'{source.prefix}/ingest/objects',
            json={
                'items': [{'bucket': name, 'key': k, 'etag': e} for k, e in etags.items()],
                'source': 's3_combine_live',
            },
        )
        assert ingested.status_code == 200, ingested.text
        assert ingested.json()['summary']['successful'] == len(COLOURS), ingested.text
        source_keys = _storage_keys(source.slug)
        source_project, source_shas = _kept_originals(source_keys)
        assert source_shas == expected_shas

        combine(api, [source.slug], target, 'S3 combine live')
        try:
            assert source.count_rows('photos') == len(COLOURS)
            assert stored_references(source.slug) == expected_refs

            assert count_rows(target, 'photos') == len(COLOURS)
            target_keys = _storage_keys(target)
            target_project, target_shas = _kept_originals(target_keys)
            assert target_project != source_project, 'the target shares the source project key'
            assert target_shas == expected_shas
            for key in [*source_keys, *target_keys]:
                _assert_file_in_store(key)
            assert stored_references(target) == expected_refs

            listed = api.get(f'{API_PREFIX}/projects/{target}/images', params={'limit': 100})
            assert listed.status_code == 200, listed.text
            cards = listed.json()['items']
            assert len(cards) == len(COLOURS), cards
            served = {
                hashlib.sha256(
                    api.get(f'{API_PREFIX}/projects/{target}/images/{c["image_id"]}/file').content
                ).hexdigest()
                for c in cards
            }
            assert served == expected_shas

            assert keys_under(client, name, prefix) == objects_before, 'the combine wrote to S3'
        finally:
            delete_project(api, target)
