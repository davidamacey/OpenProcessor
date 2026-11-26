"""The API refuses to start when the store's bucket keeps old versions (botocore ``Stubber``)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from botocore.stub import Stubber
from fastapi import FastAPI

from src.app import lifespan as lifespan_module, startup_gate
from src.clients.s3_client import make_s3_client
from src.clients.storage import s3 as s3_module
from src.clients.storage.s3 import BucketVersioningError


if TYPE_CHECKING:
    from pathlib import Path

    from botocore.client import BaseClient


class _PastTheCheckError(Exception):
    """Raised by the next startup step, proving the versioning check let the start go on."""


def _client() -> BaseClient:
    return make_s3_client(
        endpoint_url='http://127.0.0.1:9000',
        region='us-east-1',
        path_style=True,
        pool=2,
        access_key_id='id',
        secret_access_key='secret',
    )


@pytest.fixture
def bucket_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))
    monkeypatch.setenv('OP_STORAGE_S3_ENDPOINT', 'http://127.0.0.1:9000')
    monkeypatch.setenv('OP_STORAGE_S3_ALLOW_HTTP', 'true')
    monkeypatch.setattr(lifespan_module, '_preflight', lambda: None)

    async def next_step(*_args: object, **_kwargs: object) -> None:
        raise _PastTheCheckError

    monkeypatch.setattr(startup_gate, 'require_control_plane', next_step)


def _serve(monkeypatch: pytest.MonkeyPatch, stubber: Stubber, client: BaseClient) -> None:
    monkeypatch.setattr(s3_module, 's3_client_for', lambda _settings: client)
    stubber.activate()


def _start() -> None:
    async def run() -> None:
        async with lifespan_module.lifespan(FastAPI()):
            pass

    asyncio.run(run())


@pytest.mark.usefixtures('bucket_env')
@pytest.mark.parametrize('status', ['Enabled', 'Suspended'])
def test_a_bucket_that_keeps_versions_stops_the_start(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    client = _client()
    stubber = Stubber(client)
    stubber.add_response('get_bucket_versioning', {'Status': status}, {'Bucket': 'photos'})
    _serve(monkeypatch, stubber, client)
    with pytest.raises(BucketVersioningError, match='keeps old versions'):
        _start()
    stubber.assert_no_pending_responses()


@pytest.mark.usefixtures('bucket_env')
def test_a_bucket_that_never_had_versioning_lets_the_start_go_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    stubber = Stubber(client)
    stubber.add_response('get_bucket_versioning', {}, {'Bucket': 'photos'})
    _serve(monkeypatch, stubber, client)
    with pytest.raises(_PastTheCheckError):
        _start()
    stubber.assert_no_pending_responses()


@pytest.mark.usefixtures('bucket_env')
def test_a_server_without_the_call_is_refused_with_its_own_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    stubber = Stubber(client)
    stubber.add_client_error(
        'get_bucket_versioning', 'NotImplemented', 'not implemented', http_status_code=501
    )
    _serve(monkeypatch, stubber, client)
    with pytest.raises(BucketVersioningError, match='could not be read') as caught:
        _start()
    assert 'keeps old versions' not in str(caught.value)


def test_a_local_store_never_asks_a_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    monkeypatch.setattr(lifespan_module, '_preflight', lambda: None)

    def no_bucket(_settings: object) -> None:
        raise AssertionError('a local store has no bucket to ask')

    monkeypatch.setattr(s3_module, 's3_client_for', no_bucket)
    asyncio.run(lifespan_module._check_store_versioning())
