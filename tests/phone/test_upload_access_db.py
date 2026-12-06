"""The production access of the upload hooks on a real PostgreSQL (pending the wave run): the key the device
connect makes is admitted into its person's own library with that person's bytes left, and stops at once
when it is revoked; another person's library is refused (chapter 16, lane L-UP over chapter 13)."""

from __future__ import annotations

import asyncio
import secrets
from typing import Any

import psycopg
import pytest
from _accounts_rows import person
from fixtures.job_rows import make_project, sql
from limits.aio.storage import MemoryStorage
from limits.aio.strategies import MovingWindowRateLimiter

from src.services.accounts import api_keys, audit, device_connect, rate_limits
from src.services.phone.upload_access import UploadPrincipal, get_upload_access


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60
CONTEXT = audit.AuditContext(ip='203.0.113.9')


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


@pytest.fixture(autouse=True)
def _in_memory_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    shared = MemoryStorage()
    monkeypatch.setattr(rate_limits, '_limiter', lambda: MovingWindowRateLimiter(shared))


def _person(pg: Any) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return person(conn)


def _library(pg: Any, owner: int) -> Any:
    project = make_project(pg, f'ua{secrets.token_hex(4)}')
    sql(
        pg,
        "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
        project,
        owner,
    )
    return project


def test_a_device_key_is_admitted_into_its_own_library_until_it_is_revoked(pg: Any) -> None:
    anna, ben = _person(pg), _person(pg)
    annas, bens = _library(pg, anna), _library(pg, ben)
    sql(pg, 'UPDATE users SET quota_bytes = %s WHERE user_key = %s', 10_000, anna)
    made = _run(device_connect.make_device_key(anna, "Anna's iPhone", CONTEXT))
    access = get_upload_access()

    principal = _run(access.principal_of(f'Bearer {made.secret}'))
    assert principal == UploadPrincipal(credential_id=made.key.id, person_key=anna)
    assert _run(access.owns_library(principal, annas)) is True
    assert _run(access.owns_library(principal, bens)) is False
    assert _run(access.bytes_left(principal, annas)) == 10_000

    _run(api_keys.revoke_key(anna, made.key.id, CONTEXT))
    assert _run(access.principal_of(f'Bearer {made.secret}')) is None


def test_a_persons_key_without_the_upload_scope_is_not_a_device_key(pg: Any) -> None:
    anna = _person(pg)
    made = _run(
        api_keys.create_key(
            anna,
            allowed_scopes=('library.read',),
            name='reader',
            scopes=['library.read'],
            project_id=None,
            expires_at=None,
            context=CONTEXT,
        )
    )
    assert _run(get_upload_access().principal_of(f'Bearer {made.secret}')) is None
