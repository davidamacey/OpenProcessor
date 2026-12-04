"""The verify route's body: the two ways a person can start a verify, and the one a person cannot.

The service and the job are in ``test_verify.py``; here the route is called through a test client with the
service replaced, so the answer a person gets (202 or the API's usual 422) is the one pinned.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _signed_in import sign_in
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.routers.curation import backup as backup_routes
from src.routers.curation.projects import global_router
from src.schemas.curation.config_common import JobRefWire


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.schemas.curation.backup import BackupVerifyRequest


TARGET = str(uuid.uuid4())
URL = f'/curation/backup/targets/{TARGET}/verify'


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[BackupVerifyRequest]:
    bodies: list[BackupVerifyRequest] = []

    async def start_verify(_session: Any, target_id: str, body: BackupVerifyRequest) -> JobRefWire:
        assert target_id == TARGET
        bodies.append(body)
        return JobRefWire(kind='backup_verify', kind_label='Check', id='job-1', label='Check')

    monkeypatch.setattr(backup_routes.verify, 'start_verify', start_verify)
    return bodies


@pytest.fixture
def client(seen: list[BackupVerifyRequest]) -> TestClient:
    async def no_database() -> AsyncIterator[None]:
        yield None

    app = FastAPI()
    sign_in(app)
    app.include_router(global_router, prefix='/curation')
    app.dependency_overrides[get_db] = no_database
    return TestClient(app)


@pytest.mark.parametrize('mode', ['restore', 'check'])
def test_a_person_may_ask_for_either_way_to_verify(
    client: TestClient, seen: list[BackupVerifyRequest], mode: str
) -> None:
    answer = client.post(URL, json={'run_id': None, 'mode': mode})
    assert answer.status_code == 202
    assert seen[0].mode == mode


def test_a_body_without_a_mode_still_restores(
    client: TestClient, seen: list[BackupVerifyRequest]
) -> None:
    assert client.post(URL, json={}).status_code == 202
    assert seen[0].mode == 'restore'


@pytest.mark.parametrize('mode', ['auto', 'whenever', ''])
def test_the_schedules_way_and_unknown_ways_are_refused_with_a_422(
    client: TestClient, seen: list[BackupVerifyRequest], mode: str
) -> None:
    answer = client.post(URL, json={'mode': mode})
    assert answer.status_code == 422
    assert seen == []
