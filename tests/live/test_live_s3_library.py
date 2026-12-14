"""Live: a library source on an S3 bucket prefix is ingested and its photos are listed.

A library is a project of kind ``library`` (the gallery's). Its source is added the way a person adds
one (``POST /ingest/sources`` with ``backend: s3`` and a bucket prefix of the throwaway MinIO of
``docker/test/compose.s3.yml``), run (``POST /ingest/sources/{id}/run``) and followed to its end. The
assertions read the record and the library's own read routes:

- every object under the prefix is a photo of the library, with the object reference
  ``s3://<bucket>/<key>#etag=<etag>`` of the version that was fetched, and none failed;
- the timeline (``/library/timeline/buckets``, ``/library/timeline/photos``) lists exactly those
  photos, and the photo detail names each one's stored reference (folder and file name);
- each photo's stored original is served byte for byte.

Needs ``compose.s3.yml``: marked ``live_s3`` (``_classes.NEEDS_S3_OVERLAY``): tier ``py-live-s3`` runs it on a stack with the overlay, tier ``py-live`` deselects it; it never skips for a missing overlay.
"""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

import pytest

from ._ingest_support import IngestProject, count_rows, ingest_project, picture
from ._s3_support import bucket_client, put_pictures, reference, stored_references
from .conftest import wait_for_state


pytestmark = pytest.mark.live

BULK_TERMINAL = ('completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted')
COLOURS = ((200, 30, 30), (30, 200, 30), (30, 30, 200), (220, 220, 30))
PAGE = 200


def _library_photo_ids(api: Any, library: IngestProject) -> list[str]:
    """Every photo the timeline lists, bucket by bucket, page by page (undated photos last)."""
    buckets = api.get(f'{library.prefix}/library/timeline/buckets', params={'granularity': 'year'})
    assert buckets.status_code == 200, buckets.text
    body = buckets.json()
    ids: list[str] = []
    for bucket in body['buckets']:
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {'bucket': bucket['key'], 'limit': PAGE}
            if cursor:
                params['cursor'] = cursor
            page = api.get(f'{library.prefix}/library/timeline/photos', params=params)
            assert page.status_code == 200, page.text
            ids += [p['image_id'] for p in page.json()['photos']]
            cursor = page.json()['next_cursor']
            if cursor is None:
                break
    assert body['total'] == len(ids), (body['total'], ids)
    return ids


def test_library_source_on_an_s3_prefix_ingests_every_object_and_lists_the_photos(api: Any) -> None:
    client, name = bucket_client()
    prefix = f's3library-{uuid.uuid4().hex[:8]}/'
    etags = put_pictures(client, name, prefix, COLOURS)
    expected = {reference(name, k, e) for k, e in etags.items()}

    with ingest_project(api, 's3lib', kind='library') as library:
        created = api.post(
            f'{library.prefix}/ingest/sources',
            json={
                'name': 's3 library live',
                'backend': 's3',
                's3': {'bucket': name, 'prefix': prefix},
            },
        )
        assert created.status_code == 201, created.text
        source = created.json()
        assert source['backend'] == 's3', source
        assert source['can_run'], source
        started = api.post(f'{library.prefix}/ingest/sources/{source["source_id"]}/run')
        assert started.status_code == 202, started.text
        run_id = started.json()['run_id']

        def fetch() -> dict[str, Any]:
            return api.get(f'{library.prefix}/ingest/bulk/{run_id}').json()

        run = wait_for_state(fetch, lambda r: r['status'] in BULK_TERMINAL, timeout=240)
        if run['status'] not in BULK_TERMINAL:
            # A run that never ends would keep the project busy and block its deletion.
            api.post(f'{library.prefix}/ingest/bulk/{run_id}/cancel')
            wait_for_state(fetch, lambda r: r['status'] in BULK_TERMINAL, timeout=60)
        assert run['status'] == 'completed', run
        assert run['progress']['failed'] == 0, run['progress']
        assert run['progress']['ingested'] == len(COLOURS), run['progress']

        assert stored_references(library.slug) == expected
        assert count_rows(library.slug, 'photos') == len(COLOURS)

        ids = _library_photo_ids(api, library)
        assert len(set(ids)) == len(COLOURS), ids
        seen_refs: set[str] = set()
        served: set[str] = set()
        for image_id in ids:
            detail = api.get(f'{library.prefix}/library/photos/{image_id}')
            assert detail.status_code == 200, detail.text
            photo = detail.json()
            seen_refs.add(f'{photo["folder"]}/{photo["file_name"]}')
            assert photo['source_state'] == 'present', photo
            file = api.get(f'{library.prefix}/images/{image_id}/file')
            assert file.status_code == 200, file.text[:200]
            served.add(hashlib.sha256(file.content).hexdigest())
        assert seen_refs == expected
        assert served == {hashlib.sha256(picture(c)).hexdigest() for c in COLOURS}
