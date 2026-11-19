"""Live: photos in the person's own S3 bucket go in through ``/ingest/objects`` and a bulk run.

The bucket is the throwaway MinIO of ``docker/test/compose.s3.yml`` (profile ``s3test``); the stack
under test has the same ``OP_S3_*`` settings on every service that fetches objects. Objects are
put with boto3 from the host (the endpoint is the MinIO port published on 127.0.0.1), the ingest
runs through the harness API, and the assertions read the stores: 0 failed photos, and each
stored photo carries the object reference ``s3://<bucket>/<key>#etag=<etag>`` of the version that
was fetched.

MinIO's credentials are read from the environment (``AWS_ACCESS_KEY_ID``, ``AWS_SECRET_ACCESS_KEY``)
or, when those are unset, from ``artifacts_local/minio-live.env``, the file the compose overlay
reads. Nothing here prints them.
"""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import boto3
import pytest
from botocore.config import Config

from ._ingest_support import IngestProject, count, ingest_project, picture
from .conftest import REPO_ROOT, wait_for_state


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.live

BULK_TERMINAL = ('completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted')
OBJECTS_COLOURS = ((200, 30, 30), (30, 200, 30))
BULK_COLOURS = ((30, 30, 200), (220, 220, 30), (30, 220, 220))
CREDENTIAL_FILE = REPO_ROOT / 'artifacts_local' / 'minio-live.env'


def _credentials() -> tuple[str, str]:
    key, secret = os.environ.get('AWS_ACCESS_KEY_ID'), os.environ.get('AWS_SECRET_ACCESS_KEY')
    if key and secret:
        return key, secret
    assert CREDENTIAL_FILE.is_file(), (
        f'MinIO credentials: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY or create {CREDENTIAL_FILE} '
        '(docker/test/compose.s3.yml says how)'
    )
    values = dict(
        line.split('=', 1)
        for line in CREDENTIAL_FILE.read_text().splitlines()
        if '=' in line and not line.lstrip().startswith('#')
    )
    return values['AWS_ACCESS_KEY_ID'].strip(), values['AWS_SECRET_ACCESS_KEY'].strip()


@pytest.fixture(scope='module')
def bucket() -> tuple[Any, str]:
    """A boto3 client on the harness MinIO and the allowed bucket (made when missing)."""
    key, secret = _credentials()
    port = os.environ.get('S3TEST_PORT', '5392')
    client = boto3.client(
        's3',
        endpoint_url=f'http://127.0.0.1:{port}',
        region_name='us-east-1',
        aws_access_key_id=key,
        aws_secret_access_key=secret,
        config=Config(s3={'addressing_style': 'path'}, connect_timeout=5, read_timeout=30),
    )
    name = os.environ.get('S3TEST_BUCKET', 'op-s3-test')
    try:
        client.head_bucket(Bucket=name)
    except client.exceptions.ClientError:
        client.create_bucket(Bucket=name)
    return client, name


@pytest.fixture(scope='module')
def project(api: Any, opensearch: Any) -> Iterator[IngestProject]:
    with ingest_project(api, opensearch, 's3src') as handle:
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


def _stored_references(opensearch: Any, project: IngestProject) -> set[str]:
    count(opensearch, project.images_index)
    hits = opensearch.post(
        f'/{project.images_index}/_search', json={'size': 100, 'query': {'match_all': {}}}
    ).json()['hits']['hits']
    return {h['_source']['source_identifier'] for h in hits}


def test_objects_route_fetches_each_object_and_stores_its_reference(
    api: Any, opensearch: Any, project: IngestProject, bucket: tuple[Any, str]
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
    assert expected <= _stored_references(opensearch, project)


def test_bulk_run_over_a_bucket_prefix_ingests_every_object(
    api: Any, opensearch: Any, project: IngestProject, bucket: tuple[Any, str]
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
    assert expected <= _stored_references(opensearch, project)
