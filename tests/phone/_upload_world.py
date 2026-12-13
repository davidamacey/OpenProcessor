"""The fakes behind the seams of the upload service, shared by the offline tests of its hooks.

No database and no front: the accounts (:class:`UploadAccess`), the project binding, the device and photo
reads, the front's ``adopt_upload`` and the ingest are replaced at the seams the service names.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import phone_uploads as uploads
from src.domain.gps_track import AudioStreamFacts, FileTracks, StreamFacts, VideoStreamFacts
from src.schemas.curation.phone import AdoptAnswer
from src.schemas.curation.phone_upload_hooks import HookRequest
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.phone import upload_admission, upload_finish, upload_hooks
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


def device_of_key(credential: uuid.UUID) -> Any:
    """The two columns of a device row that admission reads (``DeviceRow`` has more)."""
    return SimpleNamespace(device_key=12, credential_ref=credential)


IMAGE = 'c0ffee00' * 4
AUTH = 'Bearer op_abc_secret'
ADOPTED = AdoptAnswer(
    landing_key=f'landing/7/{SHA}.5c1f6a9e-2f0b-4b0e-9d54-0a1e6c7b8d90.0',
    sha256=SHA,
    imohash='1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c',
    size=3_481_920,
)


CLIP_TRACKS = FileTracks(
    has_track=False,
    device=None,
    content_identifier=None,
    streams=StreamFacts(
        duration_s=2.0,
        width=1440,
        height=1080,
        frame_rate=30.0,
        rotation_deg=0,
        container='mov',
        start_offset_s=None,
        video=VideoStreamFacts('hvc1', 'hvc1.2.4.L120.B0', 8, 'sdr'),
        audio=AudioStreamFacts('mp4a', 'mp4a.40.2'),
    ),
    segments=(),
)
"""What the front's ``tracks`` read of a Live clip: an HEVC clip a Firefox cannot open."""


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


NOW = dt.datetime(2026, 12, 13, tzinfo=dt.UTC)
KEPT_KEY = 'store/projects/7/originals/b9/' + SHA


class FakeUploads:
    """The ``phone_uploads`` table in memory, with the rules of ``src/db/repos/phone_uploads.py`` the hook relies on:
    one row per ``(sha256, role)``, one live original per image id, a share lock that is only a read here."""

    def __init__(self) -> None:
        self.rows: dict[tuple[bytes, str], uploads.UploadRow] = {}
        self.accepts: list[uploads.NewUpload] = []
        self.requeued: list[tuple[int, str]] = []
        self.locked: list[uuid.UUID] = []
        self.error: Exception | None = None

    def add(self, **values: Any) -> uploads.UploadRow:
        base: dict[str, Any] = {
            'upload_key': len(self.rows) + 1,
            'device_key': 12,
            'role': 'original',
            'content_sha256': bytes.fromhex(SHA),
            'imohash': ADOPTED.imohash,
            'size_bytes': ADOPTED.size,
            'kept_key': KEPT_KEY,
            'extension': '',
            'image_id': None,
            'of_image_id': None,
            'local_ref': LOCAL_REF,
            'client_name': None,
            'state': 'queued',
            'due_at': NOW,
            'job_id': None,
            'crashes': 0,
            'last_error_code': None,
            'last_error_message': None,
            'created_at': NOW,
            'updated_at': NOW,
            **values,
        }
        row = uploads.UploadRow(**base)
        self.rows[(row.content_sha256, row.role)] = row
        return row

    async def accept(self, _s: Any, _project: Any, new: uploads.NewUpload) -> uploads.Accepted:
        if self.error is not None:
            raise self.error
        self.accepts.append(new)
        held = self.rows.get((new.content_sha256, new.role))
        if held is not None:
            return uploads.Accepted(held, created=False)
        if new.role == 'original' and any(
            r.image_id == new.image_id for r in self.rows.values() if r.role == 'original'
        ):
            raise uploads.ImageIdTakenError
        return uploads.Accepted(
            self.add(
                role=new.role,
                content_sha256=new.content_sha256,
                imohash=new.imohash,
                size_bytes=new.size_bytes,
                kept_key=new.kept_key,
                extension=new.extension,
                image_id=new.image_id,
                of_image_id=new.of_image_id,
                local_ref=new.local_ref,
                client_name=new.client_name,
                state=new.state,
            ),
            created=True,
        )

    async def lock_original(
        self, _s: Any, _project: Any, image_id: uuid.UUID
    ) -> uploads.UploadRow | None:
        self.locked.append(image_id)
        return next(
            (r for r in self.rows.values() if r.role == 'original' and r.image_id == image_id),
            None,
        )

    async def requeue_failed(
        self, _s: Any, _project: Any, upload_key: int, state: str = 'queued'
    ) -> uploads.UploadRow:
        self.requeued.append((upload_key, state))
        key, row = next((k, r) for k, r in self.rows.items() if r.upload_key == upload_key)
        self.rows[key] = replace(row, state=state, last_error_code=None, last_error_message=None)
        return self.rows[key]

    async def live_count(self, _s: Any, _project: Any, cap: int) -> int:
        live = [r for r in self.rows.values() if r.state != 'failed']
        return min(len(live), cap)


class World:
    """The fakes behind the seams, and the record of what was called."""

    def __init__(self) -> None:
        self.device: Any = device_of_key(CREDENTIAL)
        self.photos: dict[str, int] = {ORIGINAL: 55}
        self.open_sessions = 0
        self.sessions_open_during_calls: list[int] = []
        self.adopt_error: Exception | None = None
        self.adopt_answer: AdoptAnswer = ADOPTED
        self.keep_answer: Any = SimpleNamespace(key='store/projects/7/originals/ab/' + 'ab' * 32)
        self.ingest: IngestResult | Exception = IngestResult(status='success', image_id=IMAGE)
        self.adopted: list[tuple[int, str, str]] = []
        self.kept: list[tuple[int, list[str]]] = []
        self.ingested: list[Any] = []
        self.client_metadata: list[Any] = []
        self.recorded: list[Any] = []
        self.clips: list[Any] = []
        self.tracked: list[tuple[str, int]] = []
        self.tracks_answer: Any = CLIP_TRACKS
        self.uploads = FakeUploads()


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

    async def device_by_id(_s: Any, _project: Any, _device: Any) -> Any:
        return w.device

    async def photo_keys(_s: Any, _project: Any, ids: list[str]) -> dict[str, int]:
        return {i: w.photos[i] for i in ids if i in w.photos}

    class Client:
        async def adopt_upload(self, project_key: int, path: str, sha: str) -> AdoptAnswer:
            w.sessions_open_during_calls.append(w.open_sessions)
            w.adopted.append((project_key, path, sha))
            if w.adopt_error is not None:
                raise w.adopt_error
            return w.adopt_answer

        async def keep(self, project_key: int, keys: list[str]) -> list[Any]:
            w.sessions_open_during_calls.append(w.open_sessions)
            w.kept.append((project_key, keys))
            return [w.keep_answer]

        async def tracks(self, key: str, size: int) -> Any:
            w.sessions_open_during_calls.append(w.open_sessions)
            w.tracked.append((key, size))
            return w.tracks_answer

    async def ingest_uploaded(
        request: Any, *, registry: Any, client_metadata_of: Any = None
    ) -> BatchIngestResult:
        w.sessions_open_during_calls.append(w.open_sessions)
        w.ingested.append(request)
        w.client_metadata.append(client_metadata_of)
        if isinstance(w.ingest, Exception):
            raise w.ingest
        return BatchIngestResult(status='success', summary=IngestSummary(), results=[w.ingest])

    async def record_photo_files(
        _s: Any, project_id: Any, project_key: int, rows: list[Any]
    ) -> None:
        w.recorded.append((project_id, project_key, rows))

    async def record_motion_members(
        _s: Any, project_id: Any, project_key: int, members: list[Any]
    ) -> None:
        w.clips.append((project_id, project_key, members))

    for module in (upload_admission, upload_finish):
        monkeypatch.setattr(module, 'async_session_factory', lambda: session)
        monkeypatch.setattr(module, 'project_tx', project_tx)
    monkeypatch.setattr(upload_admission, 'device_by_id', device_by_id)
    monkeypatch.setattr(upload_admission, 'photo_keys_by_image_id', photo_keys)
    for name in ('lock_original', 'live_count'):
        monkeypatch.setattr(uploads, name, getattr(w.uploads, name))
    monkeypatch.setattr(upload_finish.photo_path, 'get_photo_path_client', lambda: Client())
    monkeypatch.setattr(upload_finish, 'ingest_uploaded', ingest_uploaded)
    monkeypatch.setattr(upload_finish, 'record_photo_files', record_photo_files)
    monkeypatch.setattr(upload_finish, 'record_motion_members', record_motion_members)
    monkeypatch.setattr(upload_finish, 'get_class_registry', lambda: 'registry')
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
