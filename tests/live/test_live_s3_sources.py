"""Live: photos in the person's own S3 bucket go in through ``/ingest/objects`` and a bulk run.

The bucket is the throwaway MinIO of ``docker/test/compose.s3.yml`` (profile ``s3test``); the stack
under test has the same ``OP_S3_*`` settings on every service that fetches objects. Objects are
put with boto3 from the host (the endpoint is the MinIO port published on 127.0.0.1), the ingest
runs through the harness API, and the assertions read the stores: 0 failed photos, and each
stored photo carries the object reference ``s3://<bucket>/<key>#etag=<etag>`` of the version that
was fetched.

The overlay's credentials are the fixed throwaway values of the disposable harness (the module
constants below), the way ``compose.yml`` fixes the harness's database secrets. A stack without the
overlay has no MinIO: the module is then skipped with that reason (``_classes.NEEDS_S3_OVERLAY``).
"""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import boto3
import pytest
from botocore.config import Config

from . import _compose
from ._ingest_support import IngestProject, ingest_project, picture
from .conftest import wait_for_state


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.live

BULK_TERMINAL = ('completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted')
OBJECTS_COLOURS = ((200, 30, 30), (30, 200, 30))
BULK_COLOURS = ((30, 30, 200), (220, 220, 30), (30, 220, 220))
# docker/test/compose.s3.yml fixes the same values for MinIO and the services that read it.
ACCESS_KEY = 'verify-s3-access'
SECRET_KEY = 'verify-s3-secret'  # nosec B105 - the throwaway credential of the disposable harness


@pytest.fixture(scope='module')
def bucket() -> tuple[Any, str]:
    """A boto3 client on the harness MinIO and the allowed bucket (made when missing)."""
    port = os.environ.get('S3TEST_PORT', '5392')
    client = boto3.client(
        's3',
        endpoint_url=f'http://127.0.0.1:{port}',
        region_name='us-east-1',
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        config=Config(s3={'addressing_style': 'path'}, connect_timeout=5, read_timeout=30),
    )
    name = os.environ.get('S3TEST_BUCKET', 'op-s3-test')
    try:
        client.head_bucket(Bucket=name)
    except client.exceptions.ClientError:
        client.create_bucket(Bucket=name)
    return client, name


@pytest.fixture(scope='module')
def project(api: Any) -> Iterator[IngestProject]:
    with ingest_project(api, 's3src') as handle:
        yield handle


def _put(
    client: Any, bucket: str, prefix: str, colours: tuple[tuple[int, int, int], ...]
) -> dict[str, str]:
    """Put one picture per colour under ``prefix``; the key to the entity tag MinIO gave it.

    The tests of this module share one project, which stores a photo once by its bytes: each test
    owns its colours, so no picture of one is a duplicate of another's.
    """
    etags = {}
    for i, colour in enumerate(colours):
        key = f'{prefix}img{i}.jpg'
        put = client.put_object(Bucket=bucket, Key=key, Body=picture(colour))
        etags[key] = put['ETag'].strip('"')
    return etags


def _reference(bucket: str, key: str, etag: str) -> str:
    return f's3://{bucket}/{quote(key, safe="/")}#etag={quote(etag, safe="")}'


def _stored_references(project: IngestProject) -> set[str]:
    """The source identifier of every photo the project's record holds."""
    out = _compose.psql(
        'SELECT source_identifier FROM photos '
        f"WHERE project_id = (SELECT id FROM projects WHERE slug = '{project.slug}')"
    )
    return set(out.splitlines())


def test_objects_route_fetches_each_object_and_stores_its_reference(
    api: Any, project: IngestProject, bucket: tuple[Any, str]
) -> None:
    client, name = bucket
    prefix = f'objects-{uuid.uuid4().hex[:8]}/'
    etags = _put(client, name, prefix, OBJECTS_COLOURS)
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
    expected = {_reference(name, k, e) for k, e in etags.items()}
    assert {r['source_identifier'] for r in body['results']} == expected
    assert expected <= _stored_references(project)


def test_bulk_run_over_a_bucket_prefix_ingests_every_object(
    api: Any, project: IngestProject, bucket: tuple[Any, str]
) -> None:
    client, name = bucket
    prefix = f'bulk-{uuid.uuid4().hex[:8]}/'
    etags = _put(client, name, prefix, BULK_COLOURS)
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
    expected = {_reference(name, k, e) for k, e in etags.items()}
    assert expected <= _stored_references(project)
