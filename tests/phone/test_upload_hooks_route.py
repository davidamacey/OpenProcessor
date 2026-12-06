"""``POST /internal/phone/v1/upload_hooks`` over HTTP, offline: the wiring between tusd's request and the
service (the forwarded ``Authorization`` header, the answer's shape and the contract). The production access
behind the route is ``test_upload_access.py``.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from src.routers.internal import phone as route
from src.services.phone.upload_access import UploadPrincipal, get_upload_access


HEADERS = {
    'Op-Library': ['photos'],
    'Op-Device': ['6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'],
    'Op-Role': ['original'],
    'Op-Sha256': ['b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9'],
    'Op-Local-Ref': ['9d2f6c0a41' + 'ab' * 27],
}
BODY = {
    'Type': 'pre-create',
    'Event': {
        'Upload': {'ID': '', 'Size': 1000, 'MetaData': {}},
        'HTTPRequest': {'Method': 'POST', 'URI': '/phone/v1/uploads/', 'Header': HEADERS},
    },
}


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(route.router)
    return app


async def _post(app: FastAPI, **kwargs: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://api-py') as client:
        return await client.post('/internal/phone/v1/upload_hooks', **kwargs)


class _Access:
    """An access whose principal a test sets; it owns nothing and has no bytes left."""

    principal: UploadPrincipal | None = None

    async def principal_of(self, _authorization: str | None) -> UploadPrincipal | None:
        return self.principal

    async def owns_library(self, _principal: UploadPrincipal, _project_id: uuid.UUID) -> bool:
        return False

    async def bytes_left(self, _principal: UploadPrincipal, _project_id: uuid.UUID) -> int:
        return 0


@pytest.mark.asyncio
async def test_the_forwarded_authorization_header_reaches_the_access_check() -> None:
    seen: list[str | None] = []

    class Access(_Access):
        async def principal_of(self, authorization: str | None) -> None:
            seen.append(authorization)

    app = _app()
    app.dependency_overrides[get_upload_access] = Access
    await _post(app, json=BODY, headers={'Authorization': 'Bearer op_k_s'})
    await _post(app, json=BODY)
    assert seen == ['Bearer op_k_s', None]


@pytest.mark.asyncio
async def test_a_library_that_will_not_bind_is_refused_like_an_unknown_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Access(_Access):
        principal = UploadPrincipal(uuid.uuid4(), 1)

    async def refuses(_request: Any, _slug: str) -> Any:
        raise HTTPException(404, 'no such project')

    monkeypatch.setattr(route, 'bind_path_project', refuses)
    app = _app()
    app.dependency_overrides[get_upload_access] = Access
    answer = (await _post(app, json=BODY)).json()
    assert json.loads(answer['HTTPResponse']['Body'])['detail']['error'] == 'library_not_writable'
    assert answer['HTTPResponse']['StatusCode'] == 403


@pytest.mark.asyncio
async def test_a_body_that_is_not_a_hook_is_a_422_not_a_guess() -> None:
    assert (await _post(_app(), json={'Type': 'pre-create'})).status_code == 422


def test_the_route_is_not_in_the_published_contract() -> None:
    assert '/internal/phone/v1/upload_hooks' not in _app().openapi()['paths']
    assert route.router.include_in_schema is False
