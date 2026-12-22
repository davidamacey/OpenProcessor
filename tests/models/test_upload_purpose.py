"""``POST /models/upload`` takes what the model is for, and nothing about what it is.

The purpose is refused with the typed code ``purpose_invalid`` before anything is stored or queued; a good one is
queued with the digest of the uploaded bytes. The task is read from the model's head by the export job, so the form
has no field for it. The row that holds the three after the job is checked in ``test_export_handler.py``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.disk_space import require_disk_space
from src.domain import model_families
from src.routers import models_export


CONTENT = b'w' * models_export.MIN_PT_BYTES


class _ReachedWorkerCheckError(Exception):
    """The request got past every refusal of the form."""


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(models_export.router, prefix='/models')
    app.dependency_overrides[require_disk_space] = lambda: None
    return TestClient(app)


def _post(data: dict[str, str]) -> Any:
    return _client().post('/models/upload', data=data, files={'file': ('wheels.pt', CONTENT)})


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reached() -> None:
        raise _ReachedWorkerCheckError

    monkeypatch.setattr(models_export, '_require_worker', reached)


@pytest.mark.parametrize(
    'purpose',
    ['', '   ', 'x' * (model_families.PURPOSE_MAX_CHARS + 1), 'wheel\x00finder'],
    ids=['empty', 'blank', 'too-long', 'nul'],
)
def test_a_purpose_that_says_nothing_or_too_much_is_refused(gate: None, purpose: str) -> None:
    response = _post({'purpose': purpose})

    assert response.status_code == 422
    assert response.json()['detail']['error'] == 'purpose_invalid'


def test_an_upload_without_a_purpose_is_refused(gate: None) -> None:
    response = _post({})

    assert response.status_code == 422
    assert response.json()['detail']['error'] == 'purpose_invalid'


def test_a_purpose_at_the_limit_is_accepted(gate: None) -> None:
    with pytest.raises(_ReachedWorkerCheckError):
        _post({'purpose': 'x' * model_families.PURPOSE_MAX_CHARS})


def test_the_form_takes_a_purpose_and_no_task() -> None:
    spec = _client().get('/openapi.json').json()
    body = spec['paths']['/models/upload']['post']['requestBody']['content']
    [schema] = body.values()
    form = spec['components']['schemas'][schema['schema']['$ref'].rsplit('/', 1)[1]]

    assert form['properties']['purpose']['description'].startswith('Required')
    assert 'task' not in form['properties']


def test_a_queued_upload_carries_the_purpose_and_the_digest_of_its_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queued: dict[str, Any] = {}

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def not_taken(*_a: Any) -> bool:
        return False

    async def stage(_content: bytes, name: str, suffix: str) -> SimpleNamespace:
        return SimpleNamespace(final_path=f'/models/{name}{suffix}', discard=lambda: None)

    async def start(**kwargs: Any) -> SimpleNamespace:
        queued.update(kwargs)
        job = SimpleNamespace(
            id=uuid.uuid4(),
            params={'model_name': 'wheels', 'triton_name': 'wheels'},
            created_at=dt.datetime(2026, 12, 21, tzinfo=dt.UTC),
        )
        return SimpleNamespace(job=job)

    @asynccontextmanager
    async def session() -> Any:
        yield None

    monkeypatch.setattr(models_export, '_require_worker', nothing)
    monkeypatch.setattr(models_export, 'async_session_factory', lambda: session)
    monkeypatch.setattr(models_export, 'ensure_not_building', nothing)
    monkeypatch.setattr(models_export, 'name_is_taken', not_taken)
    monkeypatch.setattr(models_export, 'stage_uploaded_file', stage)
    monkeypatch.setattr(models_export, 'start_export', start)

    response = _post({'purpose': '  find wheels on parked vehicles  '})

    assert response.status_code == 200
    assert queued['purpose'] == 'find wheels on parked vehicles'
    assert queued['source_sha256'] == hashlib.sha256(CONTENT).hexdigest()
