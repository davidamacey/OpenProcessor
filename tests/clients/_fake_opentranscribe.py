"""An OpenTranscribe server as an ``httpx.MockTransport`` handler (https://www.python-httpx.org/advanced/transports/).

The routes are the ones OpenTranscribe promises to other applications
(``OpenTranscribe backend/tests/fixtures/outside_caller_contract.py`` and
``docs-site/docs/developer-guide/machine-callers.md``); a call outside them fails the test. Every body is a
literal copied field for field from OpenTranscribe's own schema, with a comment that names it; nothing is imported
from OpenTranscribe. The fake records every request for the assertions and can be told to answer a call with a
status or to be down.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs

import httpx
from clients._opentranscribe_contract import breach


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


USER = 'op-service'
PASSWORD = 'correct horse battery staple'  # a test credential, the fake's own


def use_password_file(monkeypatch: pytest.MonkeyPatch, directory: Path) -> Path:
    """Put ``PASSWORD`` in a file under ``directory`` and name it as ``OP_TRANSCRIBE_PASSWORD_FILE``: the
    one way the password reaches the settings (never an environment value)."""
    path = directory / 'transcribe_password'
    path.write_text(PASSWORD + '\n', encoding='utf-8')
    monkeypatch.setenv('OP_TRANSCRIBE_PASSWORD_FILE', str(path))
    return path


# OpenTranscribe backend/app/services/captions/render.py:30-45 (voice spans, the <c.speaker> label on a speaker
# change, & < > escaped) inside the file shape of to_webvtt: a NOTE block, numbered cues, "." in the times.
VTT = """WEBVTT

NOTE Transcript of a family video

1
00:00:01.000 --> 00:00:03.500
<v Ana Souza><c.speaker>Ana Souza</c>: Tom &amp; Jerry say hi</v>

2
00:00:03.500 --> 00:00:06.000
<v Ana Souza>and then it rained</v>

3
00:00:06.250 --> 00:00:08.000
<v Speaker 2><c.speaker>Speaker 2</c>: what a day</v>
"""


@dataclass
class Recorded:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes
    query: dict[str, str]

    def form(self) -> dict[str, str]:
        return {k: v[0] for k, v in parse_qs(self.body.decode()).items()}

    def json(self) -> Any:
        import json

        return json.loads(self.body)


@dataclass
class File:
    uuid: str
    file_hash: str
    status: str = 'pending'
    language: str | None = 'en'
    trashed: bool = False
    bytes_received: int = 0
    held: bool = False
    foreign: bool = False
    """Another user's file: this caller may not delete it."""
    purge_queued: bool = False

    @property
    def visible(self) -> bool:
        """A file in the trash or under a takedown answers 404 to its owner."""
        return not self.trashed and self.status != 'quarantined'


@dataclass
class FakeOpenTranscribe:
    """The routes of the card's table. ``down`` answers every call with a connect failure."""

    files: dict[str, File] = field(default_factory=dict)
    requests: list[Recorded] = field(default_factory=list)
    tokens: set[str] = field(default_factory=set)
    issued: int = 0
    expires_in: int | None = 3600
    mfa: bool = False
    ready: bool = True
    down: bool = False
    gate_closed: bool = False
    too_large: bool = False
    may_delete: bool = True
    """``False``: a service token issued without the ``media:delete`` scope."""
    places: int | None = None
    """The service token's limit of files in work; ``None``: no limit."""
    retry_after: str | None = '30'
    upload_fails_with: int | None = None
    """Refuse an upload after its record was opened, which removes the record as the server does."""
    captions_status: int | None = None
    """Force the status of the captions route (404, 409, 503); ``None`` follows the file."""
    vtt: str = VTT
    answer: dict[tuple[str, str], int] = field(default_factory=dict)
    """``(METHOD, path suffix)`` -> a status every matching call answers with (a 401, 429, 503, 302 ...)."""
    revoke_token_after: int | None = None
    """Revoke every issued token once this many authed calls were served (a 401 follows)."""
    authed_calls: int = 0

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def calls(self, method: str, suffix: str) -> list[Recorded]:
        return [r for r in self.requests if r.method == method and r.path.endswith(suffix)]

    def add_file(self, status: str = 'completed', *, file_hash: str = '') -> File:
        file = File(str(uuid.uuid4()), file_hash or uuid.uuid4().hex, status)
        file.bytes_received = 0 if status == 'pending' else 1000
        self.files[file.uuid] = file
        return file

    def finish_purges(self) -> None:
        """The queued erasures run: each record goes, which is the last thing an erasure removes."""
        self.files = {k: f for k, f in self.files.items() if not f.purge_queued}

    # --- the handler -----------------------------------------------------------------------------

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError('down', request=request)
        if outside := breach(request):
            raise AssertionError(outside)
        path = request.url.path
        self.requests.append(
            Recorded(
                request.method,
                path,
                dict(request.headers),
                request.read(),
                dict(request.url.params),
            )
        )
        if path == '/health/ready':
            return self._ready()
        if path == '/api/auth/token':
            return self._sign_in(self.requests[-1])
        for (method, suffix), status in self.answer.items():
            if request.method == method and path.endswith(suffix):
                return httpx.Response(status, headers={'location': 'http://elsewhere.example/'})
        if not self._authorised(request):
            return httpx.Response(401, json={'detail': 'Could not validate credentials'})
        if request.method == 'DELETE' and not self.may_delete:
            return self._scope_refused()
        return self._route(request, path)

    @staticmethod
    def _scope_refused() -> httpx.Response:
        # OpenTranscribe backend/app/api/endpoints/auth/service_token_auth.py:210 (before any file is looked up)
        return httpx.Response(
            403,
            json={
                'detail': {
                    'code': 'service_token_scope_required',
                    'message': 'The service token lacks a scope this route requires.',
                    'required_scopes': ['media:delete'],
                }
            },
            headers={'WWW-Authenticate': 'Bearer error="insufficient_scope", scope="media:delete"'},
        )

    def _ready(self) -> httpx.Response:
        if self.ready:
            # OpenTranscribe backend/app/api/health.py:172-182
            return httpx.Response(200, json={'status': 'ready', 'checks': {'database': 'ok'}})
        return httpx.Response(503, json={'status': 'not_ready', 'checks': {'database': 'down'}})

    def _sign_in(self, recorded: Recorded) -> httpx.Response:
        form = recorded.form()
        if form.get('username') != USER or form.get('password') != PASSWORD:
            return httpx.Response(401, json={'detail': 'Incorrect email or password'})
        if self.mfa:
            # OpenTranscribe backend/app/api/endpoints/auth/login_completion.py:181-211
            return httpx.Response(
                200, json={'mfa_required': True, 'mfa_token': 'm', 'message': 'Enter your code'}
            )
        self.issued += 1
        token = f'token-{self.issued}'
        self.tokens.add(token)
        # OpenTranscribe backend/app/schemas/user.py:198-202 Token
        body: dict[str, Any] = {
            'access_token': token,
            'token_type': 'bearer',
            'refresh_token': f'refresh-{self.issued}',
        }
        if self.expires_in is not None:
            body['expires_in'] = self.expires_in
        return httpx.Response(200, json=body)

    def _authorised(self, request: httpx.Request) -> bool:
        if self.revoke_token_after is not None and self.authed_calls >= self.revoke_token_after:
            self.tokens.clear()
            self.revoke_token_after = None
        self.authed_calls += 1
        auth = request.headers.get('authorization', '')
        return auth.startswith('Bearer ') and auth[7:] in self.tokens

    def _route(self, request: httpx.Request, path: str) -> httpx.Response:
        method = request.method
        if method == 'POST' and path == '/api/files/prepare':
            return self._prepare(self.requests[-1])
        if method == 'POST' and path == '/api/files':
            return self._upload(request)
        parts = path.removeprefix('/api/files/').split('/')
        file = self.files.get(parts[0])
        if file is None:
            return httpx.Response(404, json={'detail': 'File not found'})
        rest = '/'.join(parts[1:])
        if method == 'GET' and rest == '':
            return self._detail(file)
        if method == 'GET' and rest == 'captions':
            return self._captions(file)
        if method == 'DELETE' and rest == '':
            return self._delete(file)
        if method == 'DELETE' and rest == 'purge':
            return self._purge(file)
        return httpx.Response(404, json={'detail': 'Not Found'})

    def _prepare(self, recorded: Recorded) -> httpx.Response:
        if self.gate_closed:
            # OpenTranscribe backend/app/legal/processing_gate.py:264
            return httpx.Response(403, json={'detail': 'processing is not allowed'})
        if self.too_large:
            return httpx.Response(413, json={'detail': 'file too large'})
        working = ('pending', 'queued', 'processing')
        in_flight = sum(f.status in working for f in self.files.values())
        if self.places is not None and in_flight >= self.places:
            # OpenTranscribe backend/app/api/endpoints/auth/service_token_auth.py: counted before the route runs
            return httpx.Response(
                429,
                json={'detail': {'code': 'service_token_concurrency_limit', 'limit': self.places}},
                headers={} if self.retry_after is None else {'Retry-After': self.retry_after},
            )
        body = recorded.json()
        # OpenTranscribe backend/app/services/files/file_hash.py cleanup_failed_duplicates
        self.files = {
            k: f
            for k, f in self.files.items()
            if f.file_hash != body['file_hash']
            or f.status not in ('error', 'cancelled', 'orphaned')
        }
        for file in self.files.values():
            if file.file_hash == body['file_hash'] and not file.trashed:
                # OpenTranscribe backend/app/api/endpoints/files/prepare_upload.py:219 (a prepared file whose bytes
                # never came is a duplicate too: its storage path is set when it is prepared)
                return httpx.Response(200, json={'file_id': file.uuid, 'is_duplicate': 1})
        file = File(str(uuid.uuid4()), body['file_hash'])
        self.files[file.uuid] = file
        # OpenTranscribe backend/app/api/endpoints/files/prepare_upload.py:246
        return httpx.Response(200, json={'file_id': file.uuid, 'is_duplicate': 0})

    def _upload(self, request: httpx.Request) -> httpx.Response:
        file = self.files.get(request.headers.get('x-file-id', ''))
        if file is None:
            # OpenTranscribe backend/app/api/endpoints/files/upload.py:_get_or_create_file_record: an id it does
            # not hold is no error, the bytes become a new file with a new id
            file = File(str(uuid.uuid4()), request.headers['x-file-hash'])
            self.files[file.uuid] = file
        if self.upload_fails_with is not None:
            del self.files[file.uuid]  # upload.py:_discard_upload
            return httpx.Response(self.upload_fails_with, json={'detail': 'forced'})
        file.bytes_received = len(self.requests[-1].body)
        file.status = 'queued'
        # OpenTranscribe backend/app/schemas/media.py:162 MediaFile (the fields OpenProcessor reads)
        return httpx.Response(
            200,
            json={'uuid': file.uuid, 'status': file.status, 'filename': 'x.m4a', 'language': None},
            headers={'X-File-ID': file.uuid},
        )

    def _detail(self, file: File) -> httpx.Response:
        if not file.visible:
            return httpx.Response(404, json={'detail': 'File not found'})
        # OpenTranscribe backend/app/schemas/media.py:328 MediaFileDetail (a part of it)
        return httpx.Response(
            200,
            json={
                'uuid': file.uuid,
                'filename': 'x.m4a',
                'user_id': str(uuid.uuid4()),
                'storage_path': 'user_1/file_1/x.m4a',
                'upload_time': '2026-12-03T10:00:00Z',
                'file_size': 1234,
                'content_type': 'audio/mp4',
                'duration': 8.0,
                'language': file.language,
                'status': file.status,
                'file_hash': file.file_hash,
                # computed from the stored bytes, so null until they have arrived
                'imohash': 'c0ffee' if file.bytes_received else None,
                'transcript_segments': [],
            },
        )

    def _captions(self, file: File) -> httpx.Response:
        if self.captions_status is not None:
            return httpx.Response(self.captions_status, json={'detail': 'forced'})
        if file.status != 'completed':
            return httpx.Response(404, json={'detail': 'No transcript available for this file'})
        # OpenTranscribe backend/app/api/endpoints/files/captions.py:98-104
        return httpx.Response(
            200, text=self.vtt, headers={'content-type': 'text/vtt; charset=utf-8'}
        )

    def _delete(self, file: File) -> httpx.Response:
        if file.foreign:
            # OpenTranscribe backend/app/services/access/delete_permissions.py get_deletable_file
            return httpx.Response(
                403, json={'detail': 'You do not have permission to access this file'}
            )
        if not file.visible:
            return httpx.Response(404, json={'detail': 'File not found'})
        if file.held:
            # OpenTranscribe backend/app/api/endpoints/files/crud.py delete_media_file
            return httpx.Response(409, json={'detail': {'error': 'FILE_UNDER_LEGAL_HOLD'}})
        if file.status == 'pending' and not file.bytes_received:
            del self.files[file.uuid]  # cancel_upload.py: an unfinished upload is destroyed at once
        else:
            file.trashed = True
        return httpx.Response(204)

    def _purge(self, file: File) -> httpx.Response:
        if file.status == 'quarantined':
            return httpx.Response(404, json={'detail': 'File not found in the trash'})
        if not file.trashed:
            return httpx.Response(409, json={'detail': {'error': 'FILE_NOT_IN_TRASH'}})
        if file.held:
            return httpx.Response(409, json={'detail': {'error': 'FILE_UNDER_LEGAL_HOLD'}})
        file.purge_queued = True
        # OpenTranscribe backend/app/schemas/trash.py:41-44 TrashPurgeQueued: queued, not finished; asked again
        # it answers 202 while the file exists and 404 once its record is gone (trash.py purge_file)
        return httpx.Response(202, json={'queued': 1})
