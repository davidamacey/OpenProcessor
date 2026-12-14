"""Live: photos in the person's own S3 bucket go in through ``/ingest/objects`` and a bulk run.

The bucket is the throwaway MinIO of ``docker/test/compose.s3.yml`` (profile ``s3test``); the stack
under test has the same ``OP_S3_*`` settings on every service that fetches objects. Objects are
put with boto3 from the host (the endpoint is the MinIO port published on 127.0.0.1), the ingest
runs through the harness API, and the assertions read the stores: 0 failed photos, and each
stored photo carries the object reference ``s3://<bucket>/<key>#etag=<etag>`` of the version that
was fetched.

The overlay's credentials are the fixed throwaway values of the disposable harness (the module
constants below), the way ``compose.yml`` fixes the harness's database secrets. The module is
marked ``live_s3`` (``_classes.NEEDS_S3_OVERLAY``) and run by tier ``py-live-s3``; tier ``py-live`` deselects it.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest

from ._ingest_support import IngestProject, ingest_project
from ._s3_support import bucket_client, put_pictures, reference, stored_references
from .conftest import wait_for_state


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.live

BULK_TERMINAL = ('completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted')
OBJECTS_COLOURS = ((200, 30, 30), (30, 200, 30))
BULK_COLOURS = ((30, 30, 200), (220, 220, 30), (30, 220, 220))


@pytest.fixture(scope='module')
def bucket() -> tuple[Any, str]:
    return bucket_client()


@pytest.fixture(scope='module')
def project(api: Any) -> Iterator[IngestProject]:
    with ingest_project(api, 's3src') as handle:
        yield handle


def test_objects_route_fetches_each_object_and_stores_its_reference(
    api: Any, project: IngestProject, bucket: tuple[Any, str]
) -> None:
    client, name = bucket
    prefix = f'objects-{uuid.uuid4().hex[:8]}/'
    etags = put_pictures(client, name, prefix, OBJECTS_COLOURS)
    resp = api.post(
        f'{project.prefix}/ingest/objects',
        json={
            'items': [{'bucket': name, 'key': k, 'etag': e} for k, e in etags.items()],
            'source': 's3_live',
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['summary']['successful'] == 2, body
    assert body['summary']['failed'] == 0, body
    expected = {reference(name, k, e) for k, e in etags.items()}
    assert {r['source_identifier'] for r in body['results']} == expected
    assert expected <= stored_references(project.slug)


def test_bulk_run_over_a_bucket_prefix_ingests_every_object(
    api: Any, project: IngestProject, bucket: tuple[Any, str]
) -> None:
    client, name = bucket
    prefix = f'bulk-{uuid.uuid4().hex[:8]}/'
    etags = put_pictures(client, name, prefix, BULK_COLOURS)
    started = api.post(
        f'{project.prefix}/ingest/bulk',
        json={'s3': {'bucket': name, 'prefix': prefix}, 'source': 's3_bulk_live'},
    )
    assert started.status_code == 202, started.text
    run_id = started.json()['run_id']

    def fetch() -> dict[str, Any]:
        return api.get(f'{project.prefix}/ingest/bulk/{run_id}').json()

    run = wait_for_state(fetch, lambda r: r['status'] in BULK_TERMINAL, timeout=180)
    assert run['status'] == 'completed', run
    progress = run['progress']
    assert progress['failed'] == 0, progress
    assert progress['ingested'] == len(BULK_COLOURS), progress
    expected = {reference(name, k, e) for k, e in etags.items()}
    assert expected <= stored_references(project.slug)
