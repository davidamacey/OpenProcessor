"""Live: the product's store on a bucket, from upload to project delete.

Needs both S3 overlays (``docker/test/README.md``, "The S3 overlay"): ``compose.s3.yml`` (the
throwaway server) and ``compose.store-s3.yml`` (every store service on the bucket ``op-store-test``);
the module is skipped, with that reason, unless ``VERIFY_COMPOSE_OVERLAYS`` names both.

A workspace project takes 20 distinct pictures. Its prefix ``projects/<key>/`` then holds the
originals (named by their SHA-256) and each photo's grid thumbnail; the originals and thumbnails read
through the API equal the objects; a ``mid_720.jpg`` object that is deleted is rendered again when it
is asked for; an export writes objects under ``derived/exports/``; the project delete leaves no
object under ``projects/<key>/`` or ``incoming/<slug>/``. A library project erases one photo from the
trash: its original and its thumbnails are gone and the others stay. A last test proves that the
server refuses a POST larger than its policy's ``content-length-range`` (lane BK10a's direct upload).

The pictures are the harness's distinct generated ones (as ``test_live_derived_files``): the public
photos of the gate walk need the real engine.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from typing import Any

import httpx
import pytest

from ._bucket import (
    OVERLAYS_MISSING,
    STORE_BUCKET,
    object_bytes,
    overlays_named,
    project_prefix,
    store_client,
)
from ._combine_support import wait_project_deleted
from ._ingest_support import ingest_project, picture
from ._s3_support import keys_under
from .conftest import JOB_TERMINAL, wait_for_state, wait_until
from .test_live_s3_library import _library_photo_ids
from .test_live_training_set_export import _label_the_detected_object


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not overlays_named(os.environ), reason=OVERLAYS_MISSING),
]

COUNT = 20
SIZE = (1000, 750)  # long side above 720, so a mid_720 rendition is a real one
POST_LIMIT = 1024
MID_SIZE = 512  # the thumbnail route's largest size (le=512), served by the mid_720 rendition


def _colour(i: int) -> tuple[int, int, int]:
    # Steps of 8 (one level encodes to the same JPEG); never the blue of the labelled photo.
    return (30 + 8 * i, 120, 90)


def _pictures(count: int) -> dict[str, bytes]:
    """File name to JPEG bytes."""
    return {f'p{i}.jpg': picture(_colour(i), size=SIZE) for i in range(count)}


def _upload(api: Any, prefix: str, files: dict[str, bytes]) -> None:
    response = api.post(
        f'{prefix}/ingest/upload',
        files=[('images', (name, data, 'image/jpeg')) for name, data in files.items()],
    )
    assert response.status_code == 200, response.text
    assert response.json()['summary']['successful'] == len(files), response.text


def _image_ids(api: Any, prefix: str) -> list[str]:
    page = api.get(f'{prefix}/images', params={'limit': 100})
    assert page.status_code == 200, page.text
    return [card['image_id'] for card in page.json()['items']]


def _original_key(prefix: str, data: bytes) -> str:
    sha = hashlib.sha256(data).hexdigest()
    return f'{prefix}originals/{sha[:2]}/{sha}'


def _thumbnail(api: Any, project_prefix_: str, image_id: str, size: int) -> bytes:
    response = api.get(f'{project_prefix_}/images/{image_id}/thumbnail', params={'size': size})
    assert response.status_code == 200, (image_id, response.text[:200])
    assert response.content[:2] == b'\xff\xd8'
    content: bytes = response.content
    return content


def test_a_project_lives_in_the_bucket_from_upload_to_delete(api: Any) -> None:
    client = store_client()
    files = _pictures(COUNT)
    with ingest_project(api, 'bucket') as project:
        _upload(api, project.prefix, files)
        prefix = project_prefix(project.slug)
        ids = _image_ids(api, project.prefix)
        assert len(ids) == COUNT, ids

        originals = keys_under(client, STORE_BUCKET, f'{prefix}originals/')
        assert originals == {_original_key(prefix, data) for data in files.values()}
        for data in files.values():
            assert object_bytes(client, _original_key(prefix, data)) == data
        thumbs = keys_under(client, STORE_BUCKET, f'{prefix}derived/thumbs/')
        for image_id in ids:
            assert f'{prefix}derived/thumbs/{image_id}/grid_360.jpg' in thumbs, image_id

        served = {
            hashlib.sha256(api.get(f'{project.prefix}/images/{i}/file').content).hexdigest()
            for i in ids
        }
        assert served == {key.rsplit('/', 1)[1] for key in originals}, 'the API served other bytes'
        for image_id in ids:
            key = f'{prefix}derived/thumbs/{image_id}/grid_360.jpg'
            assert _thumbnail(api, project.prefix, image_id, 360) == object_bytes(client, key)

        mid = f'{prefix}derived/thumbs/{ids[0]}/mid_720.jpg'
        first = _thumbnail(api, project.prefix, ids[0], MID_SIZE)
        assert mid in keys_under(client, STORE_BUCKET, mid), 'the first ask wrote no mid_720.jpg'
        assert object_bytes(client, mid) == first
        client.delete_object(Bucket=STORE_BUCKET, Key=mid)
        again = _thumbnail(api, project.prefix, ids[0], MID_SIZE)
        assert wait_until(lambda: mid in keys_under(client, STORE_BUCKET, mid), timeout=60)
        assert again[:2] == b'\xff\xd8'

        _label_the_detected_object(api, project)
        exported = api.post(f'{project.prefix}/export/yolo', json={'excluded_detectors': []})
        assert exported.status_code == 200, exported.text
        exports = keys_under(client, STORE_BUCKET, f'{prefix}derived/exports/')
        assert any('/labels/' in key for key in exports), sorted(exports)[:5]
        slug = project.slug

    wait_project_deleted(api, slug)
    assert wait_until(
        lambda: (
            not keys_under(client, STORE_BUCKET, prefix)
            and not keys_under(client, STORE_BUCKET, f'incoming/{slug}/')
        ),
        timeout=240,
    ), 'the project delete left objects in the bucket'


def test_erasing_a_photo_from_the_trash_removes_its_objects_and_keeps_the_others(
    api: Any,
) -> None:
    client = store_client()
    files = _pictures(3)
    with ingest_project(api, 'bucketlib', kind='library') as library:
        _upload(api, library.prefix, files)
        prefix = project_prefix(library.slug)
        ids = _library_photo_ids(api, library)
        assert len(ids) == len(files), ids
        before = keys_under(client, STORE_BUCKET, f'{prefix}originals/')
        assert len(before) == len(files)
        gone = ids[0]
        assert keys_under(client, STORE_BUCKET, f'{prefix}derived/thumbs/{gone}/')

        trashed = api.post(
            f'{library.prefix}/library/photos/trash', json={'selection': {'image_ids': [gone]}}
        )
        assert trashed.status_code == 200, trashed.text
        dry = api.post(f'{library.prefix}/library/trash/empty', json={'dry_run': True})
        assert dry.status_code == 200, dry.text
        assert dry.json()['n_photos'] == 1, dry.json()
        emptied = api.post(f'{library.prefix}/library/trash/empty', json={'confirm_count': 1})
        assert emptied.status_code in (200, 202), emptied.text
        job_id = emptied.json()['job_id']

        def fetch() -> dict[str, Any]:
            job = api.get(f'{library.prefix}/jobs/{job_id}')
            assert job.status_code == 200, job.text
            body: dict[str, Any] = job.json()
            return body

        job = wait_for_state(fetch, lambda j: j['status'] in JOB_TERMINAL, timeout=240)
        assert job['status'] == 'completed', job

        assert not keys_under(client, STORE_BUCKET, f'{prefix}derived/thumbs/{gone}/')
        after = keys_under(client, STORE_BUCKET, f'{prefix}originals/')
        assert len(before - after) == 1, (before, after)
        for other in ids[1:]:
            assert keys_under(client, STORE_BUCKET, f'{prefix}derived/thumbs/{other}/')
        slug = library.slug

    wait_project_deleted(api, slug)
    assert wait_until(lambda: not keys_under(client, STORE_BUCKET, prefix), timeout=240)


def test_the_server_refuses_a_post_larger_than_its_policy_limit() -> None:
    """Lane BK10a's direct upload signs a POST policy with ``content-length-range``; the server must
    enforce it. boto3 builds the policy; the bodies go straight to the server."""
    client = store_client()
    key = f'probe/post-policy-{uuid.uuid4().hex[:8]}'
    signed = client.generate_presigned_post(
        STORE_BUCKET, key, Conditions=[['content-length-range', 0, POST_LIMIT]], ExpiresIn=60
    )
    try:
        too_big = httpx.post(
            signed['url'],
            data=signed['fields'],
            files={'file': ('big.bin', b'x' * (POST_LIMIT + 1))},
            timeout=30.0,
        )
        assert 400 <= too_big.status_code < 500, (too_big.status_code, too_big.text[:200])
        assert not keys_under(client, STORE_BUCKET, key), 'an oversize body was stored'
        small = httpx.post(
            signed['url'],
            data=signed['fields'],
            files={'file': ('small.bin', b'x' * 100)},
            timeout=30.0,
        )
        assert small.status_code in (200, 201, 204), (small.status_code, small.text[:200])
        assert keys_under(client, STORE_BUCKET, key) == {key}
    finally:
        client.delete_object(Bucket=STORE_BUCKET, Key=key)
