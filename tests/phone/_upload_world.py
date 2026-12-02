"""The fakes behind the seams of the upload service, shared by the offline tests of its hooks.

No database and no front: the accounts (:class:`UploadAccess`), the project binding, the device and photo
reads, the front's ``adopt_upload`` and the ingest are replaced at the seams the service names.
"""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos.phone_upload import UploadDevice
from src.schemas.curation.phone_upload_hooks import HookRequest
from src.services.phone import upload_admission, upload_hooks
from src.services.phone.upload_access import UploadPrincipal
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest

CREDENTIAL = uuid.UUID('11111111-1111-4111-8111-111111111111')
PRINCIPAL = UploadPrincipal(credential_id=CREDENTIAL, person_key=3)
PROJECT_ID = uuid.UUID('22222222-2222-4222-8222-222222222222')
DEVICE_ID = '6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'
SHA = 'b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9'
LOCAL_REF = '9d2f6c0a41' + 'ab' * 27
ORIGINAL = '3fa85f6457174562b3fc2c963f66afa6'
IMAGE = 'c0ffee00' * 4
AUTH = 'Bearer op_abc_secret'


class FakeAccess:
    def __init__(
        self,
        principal: UploadPrincipal | None = PRINCIPAL,
        *,
        owns: bool = True,
        left: int | None = None,
    ) -> None:
        self.principal = principal
        self.owns = owns
        self.left = left
        self.seen: list[str | None] = []

    async def principal_of(self, authorization: str | None) -> UploadPrincipal | None:
        self.seen.append(authorization)
        return self.principal

    async def owns_library(self, principal: UploadPrincipal, project_id: uuid.UUID) -> bool:
        return self.owns

    async def bytes_left(self, principal: UploadPrincipal, project_id: uuid.UUID) -> int | None:
        return self.left


class World:
    """The fakes behind the seams, and the record of what was called."""

    def __init__(self) -> None:
        self.device: UploadDevice | None = UploadDevice(device_key=12, credential_ref=CREDENTIAL)
        self.photos: dict[str, int] = {ORIGINAL: 55}
        self.open_sessions = 0
        self.sessions_open_during_calls: list[int] = []


def install_world(monkeypatch: pytest.MonkeyPatch) -> World:
    """Put the fakes behind the seams of the service and return the record of what they were asked."""
    w = World()

    @asynccontextmanager
    async def session() -> AsyncIterator[str]:
        w.open_sessions += 1
        try:
            yield 'session'
        finally:
            w.open_sessions -= 1

    @asynccontextmanager
    async def project_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    async def device_of(_s: Any, _project: Any, _device: Any) -> UploadDevice | None:
        return w.device

    async def photo_keys(_s: Any, _project: Any, ids: list[str]) -> dict[str, int]:
        return {i: w.photos[i] for i in ids if i in w.photos}

    monkeypatch.setattr(upload_admission, 'async_session_factory', lambda: session)
    monkeypatch.setattr(upload_admission, 'project_tx', project_tx)
    monkeypatch.setattr(upload_admission, 'device_of', device_of)
    monkeypatch.setattr(upload_admission, 'photo_keys_by_image_id', photo_keys)
    return w


async def bind(slug: str) -> Any:
    if slug != 'photos':
        raise UploadRefusedError('library_not_writable')
    return SimpleNamespace(kind='library', id=PROJECT_ID, lock_key=7)


def headers(**over: str | None) -> dict[str, list[str]]:
    facts = {
        'Op-Library': 'photos',
        'Op-Device': DEVICE_ID,
        'Op-Role': 'original',
        'Op-Sha256': SHA,
        'Op-Local-Ref': LOCAL_REF,
        **over,
    }
    return {name: [value] for name, value in facts.items() if value is not None}


def hook(
    kind: str,
    *,
    header: dict[str, list[str]] | None = None,
    metadata: dict[str, str] | None = None,
    size: int | None = 3_481_920,
    upload_id: str | None = None,
    path: str | None = None,
) -> HookRequest:
    upload: dict[str, Any] = {'ID': upload_id, 'Size': size, 'MetaData': metadata or {}}
    if path is not None:
        upload['Storage'] = {'Type': 'filestore', 'Path': path}
    return HookRequest.model_validate(
        {
            'Type': kind,
            'Event': {
                'Upload': upload,
                'HTTPRequest': {
                    'Method': 'POST',
                    'URI': '/phone/v1/uploads/',
                    'Header': header if header is not None else headers(),
                },
            },
        }
    )


def refusal_of(answer: dict[str, Any]) -> tuple[int, str, str]:
    """``(status, code, sentence)`` of a refusing hook answer."""
    sent = answer['HTTPResponse']
    detail = json.loads(sent['Body'])['detail']
    return sent['StatusCode'], detail['error'], detail['message']


async def create(
    request: HookRequest, access: FakeAccess | None = None, auth: str | None = AUTH
) -> dict[str, Any]:
    answer = await upload_hooks.handle_hook(request, auth, access=access or FakeAccess(), bind=bind)
    return answer.to_wire()
