"""The reserved ``core`` library takes no phone: its phone routes and its pairing refuse with 409 ``project_reserved``.

``core`` is the built-in library of the inference API routes, reachable by URL like any library, and its Phones
page offered a pairing QR. A phone paired to it would back up into a library no person owns. Patch, archive and
delete already refuse a reserved project; every phone and pairing route now does too.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.routing import APIRoute

from src.core.exceptions import RequestRejectedError
from src.routers.curation import phone
from src.routers.curation._common import router
from src.services.accounts import audit, device_connect, device_pairing
from src.services.library import scope


CONTEXT = audit.AuditContext(ip='203.0.113.5', user_agent='test')


def _bound(*, reserved: bool, kind: str = 'library') -> Any:
    record = SimpleNamespace(slug='core', kind=kind, reserved=reserved)
    return SimpleNamespace(record=record)


@pytest.fixture
def bind(monkeypatch: pytest.MonkeyPatch) -> Any:
    def bind(*, reserved: bool) -> None:
        monkeypatch.setattr(scope, 'current_project', lambda: _bound(reserved=reserved))

    return bind


def test_a_phone_route_of_the_reserved_library_answers_project_reserved(bind: Any) -> None:
    bind(reserved=True)
    with pytest.raises(RequestRejectedError) as refused:
        scope.require_unreserved_library()
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'project_reserved'
    assert 'core' in refused.value.detail['message']


def test_a_phone_route_of_a_persons_library_is_allowed(
    bind: Any,
) -> None:  # smoke: a phone route of a persons library is allowed
    bind(reserved=False)
    scope.require_unreserved_library()


def test_every_phone_route_of_a_library_carries_the_check() -> None:
    phone_routes = [
        r for r in router.routes if isinstance(r, APIRoute) and '/library/phone/' in r.path
    ]
    assert len(phone_routes) >= 20
    bare = [
        r.path
        for r in phone_routes
        if not any(d.dependency is phone.require_phone_library for d in r.dependencies)
    ]
    assert bare == []


class _Registry:
    def __init__(self, reserved: bool) -> None:
        self.reserved = reserved

    async def lookup(self, slug: str) -> Any:
        return SimpleNamespace(slug=slug, reserved=self.reserved)


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Any:
    async def counted(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(device_connect.rate_limits, 'count', counted)
    monkeypatch.setattr(device_pairing.rate_limits, 'count', counted)

    def install(reserved: bool) -> None:
        monkeypatch.setattr(scope, 'get_project_registry', lambda: _Registry(reserved))

    return install


@pytest.mark.asyncio
async def test_a_pairing_for_the_reserved_library_is_refused_before_a_code_is_made(
    registry: Any,
) -> None:
    registry(True)
    with pytest.raises(RequestRejectedError) as refused:
        await device_pairing.start(7, 'core', CONTEXT)
    assert (refused.value.status_code, refused.value.detail['error']) == (409, 'project_reserved')


@pytest.mark.asyncio
async def test_a_device_connect_for_the_reserved_library_is_refused(registry: Any) -> None:
    registry(True)
    with pytest.raises(RequestRejectedError) as refused:
        await device_connect.issue_code(
            7,
            project_slug='core',
            device_name='Phone',
            platform='ios',
            challenge='c' * 43,
            state='s',
            context=CONTEXT,
        )
    assert (refused.value.status_code, refused.value.detail['error']) == (409, 'project_reserved')
