"""The API refuses to start with direct upload on and a store that is not a bucket."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI

from src.app import lifespan as lifespan_module, startup_gate
from src.config.env import EnvError


if TYPE_CHECKING:
    from pathlib import Path


class _PastTheCheckError(Exception):
    """Raised by the next startup step, proving the direct-upload check let the start go on."""


@pytest.fixture(autouse=True)
def _startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lifespan_module, '_preflight', lambda: None)

    async def no_bucket_to_ask() -> None:
        return None

    async def next_step(*_args: object, **_kwargs: object) -> None:
        raise _PastTheCheckError

    monkeypatch.setattr(lifespan_module, '_check_store_versioning', no_bucket_to_ask)
    monkeypatch.setattr(startup_gate, 'require_control_plane', next_step)
    for name in (
        'OP_UPLOAD_DIRECT',
        'OP_STORAGE_S3_PUBLIC_ENDPOINT',
        'OP_S3_MAX_OBJECT_MB',
        'OP_STORAGE_S3_ALLOW_HTTP',
    ):
        monkeypatch.delenv(name, raising=False)


def _start() -> None:
    async def run() -> None:
        async with lifespan_module.lifespan(FastAPI()):
            pass

    asyncio.run(run())


def _bucket(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))


def test_direct_upload_on_a_local_store_stops_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    monkeypatch.setenv('OP_UPLOAD_DIRECT', 'true')
    with pytest.raises(EnvError, match='OP_UPLOAD_DIRECT') as caught:
        _start()
    assert 'needs a bucket store' in str(caught.value)


def test_direct_upload_on_a_bucket_starts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _bucket(monkeypatch, tmp_path)
    monkeypatch.setenv('OP_UPLOAD_DIRECT', 'true')
    with pytest.raises(_PastTheCheckError):
        _start()


@pytest.mark.parametrize('store', ['file:///data/store', 's3://photos'])
def test_direct_upload_off_starts_on_any_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store: str
) -> None:
    _bucket(monkeypatch, tmp_path)
    monkeypatch.setenv('OP_STORAGE_URL', store)
    with pytest.raises(_PastTheCheckError):
        _start()


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('OP_UPLOAD_DIRECT', 'maybe'),
        ('OP_S3_MAX_OBJECT_MB', '0'),
        ('OP_STORAGE_S3_PUBLIC_ENDPOINT', 'http://photos.example.test'),
        ('OP_STORAGE_S3_PUBLIC_ENDPOINT', 'photos.example.test'),
    ],
)
def test_a_malformed_direct_upload_setting_stops_the_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, value: str
) -> None:
    _bucket(monkeypatch, tmp_path)
    monkeypatch.setenv('OP_UPLOAD_DIRECT', 'true')
    monkeypatch.setenv(name, value)
    with pytest.raises(EnvError, match=name):
        _start()
