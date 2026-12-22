"""The one write an archived or read-only library takes: a phone deleting its own row there and keeping its
key (change library).

The real phone router behind the real ``bind_path_project``; the handler's service is a stand-in that records
what reached it. Who may keep the key is proved in ``test_phone_offline.py``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, ProjectStatus, resources_for_new
from src.core.db_session import get_db
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.routers.curation import _project_deps, phone as phone_router
from src.services.phone import devices


DEVICE = '6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'
PHONE = '/curation/projects/family/library/phone'
ROW = f'{PHONE}/devices/{DEVICE}'


def _record(status: ProjectStatus) -> ProjectRecord:
    now = dt.datetime.now(dt.UTC).isoformat()
    record = ProjectRecord(
        slug='family',
        display_name='Family',
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new('family', base_curation_config()),
    )
    return dataclasses.replace(record, status=status)


@pytest.fixture
def reached(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """The ``keep_key`` of every forget the guard let through to the handler."""
    seen: list[bool] = []

    async def forget_device(*_args: object, keep_key: bool, **_kw: object) -> None:
        seen.append(keep_key)
        raise devices.not_found()

    monkeypatch.setattr(devices, 'forget_device', forget_device)
    monkeypatch.setattr(phone_router, 'current_project_id', lambda: None)
    return seen


def _client(monkeypatch: pytest.MonkeyPatch, status: ProjectStatus, stale: bool) -> TestClient:
    record = _record(status)

    class Registry:
        def __init__(self) -> None:
            self.stale = stale

        async def lookup(self, _slug: str) -> ProjectRecord:
            return record

    class Store:
        async def ensure_fresh(self) -> None:
            return None

    async def may_reach(*_args: object, **_kw: object) -> bool:
        return True

    monkeypatch.setattr(_project_deps, 'get_project_registry', Registry)
    monkeypatch.setattr(_project_deps.membership, 'may_reach', may_reach)
    monkeypatch.setattr('src.services.config_store.get_config_store', Store)
    app = FastAPI()
    app.include_router(
        phone_router.router,
        prefix='/curation/projects/{project}',
        dependencies=[Depends(_project_deps.bind_path_project)],
    )
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.dependency_overrides[phone_router.require_phone_library] = lambda: None
    app.dependency_overrides[phone_router.device_caller] = lambda: None
    app.dependency_overrides[phone_router.credential_port] = lambda: None
    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app)


def _refusal(answer: Any) -> tuple[int, str]:
    return answer.status_code, answer.json()['detail']['error']


@pytest.mark.parametrize(
    ('status', 'stale', 'refusal'),
    [('archived', False, 'project_archived'), ('active', True, 'project_read_only')],
    ids=['archived', 'read only'],
)
def test_a_read_only_library_lets_only_a_leaving_phone_through(
    reached: list[bool],
    monkeypatch: pytest.MonkeyPatch,
    status: ProjectStatus,
    stale: bool,
    refusal: str,
) -> None:
    client = _client(monkeypatch, status, stale)

    for query in ('', '?keep_key=false', '?keep_key=nonsense', '?keep_key=true&keep_key=false'):
        assert _refusal(client.delete(ROW + query)) == (409, refusal), query
    for method, path in (('put', ROW), ('delete', f'{PHONE}/sync/ack'), ('post', f'{PHONE}/hints')):
        answer = client.request(method, f'{path}?keep_key=true')
        assert _refusal(answer) == (409, refusal), (method, path)
    assert reached == []

    assert _refusal(client.delete(f'{ROW}?keep_key=true')) == (404, 'device_not_found')
    assert reached == [True]
