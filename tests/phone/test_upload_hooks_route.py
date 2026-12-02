"""``POST /internal/phone/v1/upload_hooks`` over HTTP, offline: the wiring between tusd's request and the
service (the forwarded ``Authorization`` header, the answer's shape, the contract and the default access).
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from src.routers.internal import phone as route
from src.services.phone.upload_access import ClosedUploadAccess, get_upload_access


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


@pytest.mark.asyncio
async def test_with_no_accounts_on_the_line_every_creation_is_refused_closed() -> None:
    assert isinstance(get_upload_access(), ClosedUploadAccess)
    response = await _post(_app(), json=BODY, headers={'Authorization': 'Bearer op_a_b'})

    assert response.status_code == 200, 'tusd treats any non-2xx answer of a hook as a 500'
    answer = response.json()
    assert answer['RejectUpload'] is True
    assert answer['HTTPResponse']['StatusCode'] == 401
    assert json.loads(answer['HTTPResponse']['Body'])['detail']['error'] == 'credential_refused'


@pytest.mark.asyncio
async def test_the_forwarded_authorization_header_reaches_the_access_check() -> None:
    seen: list[str | None] = []

    class Access(ClosedUploadAccess):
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
    from src.services.phone.upload_access import UploadPrincipal

    class Access(ClosedUploadAccess):
        async def principal_of(self, authorization: str | None) -> UploadPrincipal:
            return UploadPrincipal(uuid.uuid4(), 1)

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
