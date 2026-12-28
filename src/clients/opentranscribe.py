"""The client of the person's own OpenTranscribe server (chapter 14).

Routes, answers and limits are OpenTranscribe's: the ones its page for other applications promises
(``OpenTranscribe docs-site/docs/developer-guide/machine-callers.md``), in its code (``backend/app/...``):
sign in ``api/endpoints/auth/login.py:490`` (OAuth2 password form, answer ``schemas/user.py:198`` ``Token``;
a user with two-step sign-in gets ``mfa_required`` instead, ``auth/login_completion.py:181``), prepare
``api/endpoints/files/prepare_upload.py:162``, upload ``files/__init__.py:166``, status ``files/single_file.py:113``,
captions ``files/captions.py:48``, delete ``files/cancel_upload.py:24`` and ``files/trash.py:136``, readiness
``api/health.py:172``. OpenTranscribe 0.8.0 and later issues service tokens (scopes ``media:submit``, ``media:read``
and ``media:delete``): with ``OP_TRANSCRIBE_TOKEN_FILE`` set the client sends the token as the Bearer header and never
signs in. An older server has none, so the client signs in as a dedicated user. The address is the server's own, with
no ``/api`` (the client adds it).

httpx 0.29.0 does the transport work (https://www.python-httpx.org/advanced/transports/ and ``/advanced/timeouts/``):
the transport's own ``retries`` retries a failed *connect* only, a 5xx, a 429 or a read timeout ends the call as
:class:`TranscribeUnreachableError` and the sweep tries again later, and nothing is retried by hand. Redirects are not
followed (https://www.python-httpx.org/quickstart/#redirection-and-history): a 3xx is an error, so audio can never be
carried to another host. The password and the tokens never appear in an error or a log line.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

import httpx

from src.domain.video_transcript import FILE_PENDING, FILE_STATUSES
from src.domain.wire_ids import parse_dashed


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from src.config.opentranscribe import TranscribeSettings

CONNECT_RETRIES: Final = 2
"""Connection attempts httpx repeats on its own after a failed connect (nothing else is retried)."""
TIMEOUT: Final = httpx.Timeout(10.0, connect=5.0, pool=5.0)
UPLOAD_TIMEOUT: Final = httpx.Timeout(10.0, connect=5.0, write=120.0, pool=5.0)
MAX_CONNECTIONS: Final = 4
TOKEN_MARGIN_S: Final = 120
"""A cached token expires this long before OpenTranscribe's does."""
DEFAULT_TOKEN_LIFE_S: Final = 3_600
SPEAKER_PLACEHOLDER: Final = 'Speaker {number}'
CONTENT_TYPE: Final = 'audio/mp4'
"""The type of the ``.m4a`` the job sends; OpenTranscribe checks it against the file's first bytes."""
BUSY_DEFAULT_S: Final = 30
BUSY_MAX_S: Final = 600
DELETE_SCOPE: Final = 'transcribe_delete_scope'
DELETE_FILE: Final = 'transcribe_delete_file'


class TranscribeError(Exception):
    """Base of the errors of this client."""


class TranscribeNotConfiguredError(TranscribeError):
    """No address, credential (token, or user and password) is set; ``variable`` names the first one missing."""

    def __init__(self, variable: str) -> None:
        super().__init__(f'{variable} is not set')
        self.variable = variable


class TranscribeUnreachableError(TranscribeError):
    """The server did not answer in time or answered that it cannot serve now (connect, timeout, 5xx, 429,
    a redirect). The next sweep tries again."""


class TranscribeBusyError(TranscribeUnreachableError):
    """The server has no free place for another file, or this client asked too often (429); it may be asked again
    after ``retry_after_s`` seconds."""

    def __init__(self, retry_after_s: int) -> None:
        super().__init__(f'the server is busy for {retry_after_s} s')
        self.retry_after_s = retry_after_s


class TranscribeRefusedError(TranscribeError):
    """The server, or this deployment, refuses the connection: ``code`` is ``transcribe_login``,
    ``transcribe_mfa``, ``transcribe_not_allowed`` or ``transcribe_url_remote``."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class TranscribeTooLargeError(TranscribeError):
    """The server refused the file as over its upload limit (413)."""


class TranscribeHeldError(TranscribeError):
    """The server keeps a file from deletion (409: a hold or a takedown review)."""


class TranscribeDeleteRefusedError(TranscribeError):
    """The server refuses a deletion (403): ``code`` is :data:`DELETE_SCOPE` when the service token lacks
    ``media:delete`` (so every deletion is refused), else :data:`DELETE_FILE` (this file is not this caller's to
    delete)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class TranscribeAnswerError(TranscribeError):
    """An answer that does not have the expected shape; never guessed at."""


class TokenCache(Protocol):
    """Where the one access token of this deployment is kept between workers (Valkey, in production)."""

    async def get(self) -> str | None: ...

    async def set(self, token: str, ttl_s: int) -> None: ...

    async def delete(self) -> None: ...


class Captions(enum.Enum):
    """What :meth:`OpenTranscribeClient.captions` answers when there is no text."""

    NOT_READY = 'not_ready'
    NONE = 'none'


@dataclass(frozen=True)
class Prepared:
    file_id: str
    is_duplicate: bool


@dataclass(frozen=True)
class Uploaded:
    file_id: str
    """The file that holds the bytes: a new one when the server had dropped the record of the id sent."""
    status: str


@dataclass(frozen=True)
class FileInfo:
    uuid: str
    status: str
    language: str | None
    awaits_upload: bool
    """The file was prepared and its bytes never arrived."""


class Purge(enum.Enum):
    """What :meth:`OpenTranscribeClient.purge` answers."""

    ACCEPTED = 'accepted'
    """The erasure is queued; the file still exists."""
    GONE = 'gone'


def build_transport() -> httpx.AsyncBaseTransport:
    """The transport of a client: connection retries and a small pool."""
    return httpx.AsyncHTTPTransport(
        retries=CONNECT_RETRIES, limits=httpx.Limits(max_connections=MAX_CONNECTIONS)
    )


def _file_path(file_id: str, suffix: str = '') -> str:
    wire = parse_dashed(file_id)
    if wire is None:
        raise TranscribeAnswerError('a file id that is not a uuid')
    return f'/api/files/{wire}{suffix}'


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        raise TranscribeAnswerError('an answer that is not JSON') from None
    if not isinstance(body, dict):
        raise TranscribeAnswerError('an answer that is not an object')
    return body


def _text_field(body: dict[str, Any], name: str) -> str:
    value = body.get(name)
    if not isinstance(value, str) or not value:
        raise TranscribeAnswerError(f'an answer with no {name}')
    return value


def _retry_after_s(response: httpx.Response) -> int:
    """The seconds of ``Retry-After`` (RFC 9110 section 10.2.3) within bounds; OpenTranscribe sends seconds, so a
    date or a missing header is the default."""
    sent = response.headers.get('retry-after', '')
    seconds = int(sent) if sent.isascii() and sent.isdigit() else BUSY_DEFAULT_S
    return min(max(1, seconds), BUSY_MAX_S)


def _lacks_scope(response: httpx.Response) -> bool:
    """Whether a 403 is about the service token itself, not about one file: RFC 6750 section 3.1, which
    OpenTranscribe follows (``docs-site/docs/authentication/service-tokens.md``)."""
    return 'error="insufficient_scope"' in response.headers.get('www-authenticate', '')


class OpenTranscribeClient:
    """One delivery's connection. Close it with :meth:`aclose` (the job wrapper does)."""

    def __init__(
        self,
        settings: TranscribeSettings,
        cache: TokenCache,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._cache = cache
        self._http = httpx.AsyncClient(
            base_url=settings.url,
            transport=transport if transport is not None else build_transport(),
            timeout=TIMEOUT,
            follow_redirects=False,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    # --- the connection --------------------------------------------------------------------------

    async def _sign_in(self) -> str:
        missing = self._settings.missing()
        if missing is not None:
            raise TranscribeNotConfiguredError(missing)
        response = await self._guarded(
            lambda: self._http.post(
                '/api/auth/token',
                data={
                    'username': self._settings.username,
                    'password': self._settings.password.get_secret_value(),
                },
            )
        )
        if response.status_code == 200:
            body = _json(response)
            if body.get('mfa_required') or body.get('mfa_enrollment_required'):
                raise TranscribeRefusedError('transcribe_mfa')
            token = _text_field(body, 'access_token')
            life = body.get('expires_in')
            life_s = life if isinstance(life, int) and life > 0 else DEFAULT_TOKEN_LIFE_S
            await self._cache.set(token, max(1, life_s - TOKEN_MARGIN_S))
            return token
        if response.status_code in (400, 401):
            raise TranscribeRefusedError('transcribe_login')
        raise self._error(response)

    async def authenticate(self) -> None:
        """Sign in when no token is cached (the sweep's check that the user and password are accepted)."""
        await self._token()

    async def _token(self) -> str:
        if self._settings.uses_token:
            return self._settings.token.get_secret_value()
        return await self._cache.get() or await self._sign_in()

    @staticmethod
    async def _guarded(send: Callable[[], Awaitable[httpx.Response]]) -> httpx.Response:
        try:
            response = await send()
        except (httpx.TimeoutException, httpx.TransportError):
            raise TranscribeUnreachableError('the server did not answer') from None
        if 300 <= response.status_code < 400:
            raise TranscribeUnreachableError(
                'the server answered with a redirect, which is not followed'
            )
        return response

    async def _authed(self, attempt: Callable[[str], Awaitable[httpx.Response]]) -> httpx.Response:
        """``attempt(token)`` with the cached token; a 401 drops the token, signs in once and repeats the one
        call once; a second 401 is a refusal."""
        token = await self._token()
        response = await self._guarded(lambda: attempt(token))
        if response.status_code != 401:
            return response
        if self._settings.uses_token:
            raise TranscribeRefusedError('transcribe_login')
        await self._cache.delete()
        token = await self._sign_in()
        response = await self._guarded(lambda: attempt(token))
        if response.status_code == 401:
            raise TranscribeRefusedError('transcribe_login')
        return response

    @staticmethod
    def _error(response: httpx.Response) -> TranscribeError:
        """The error of a status no caller of this client expects."""
        code = response.status_code
        if code == 403:
            return TranscribeRefusedError('transcribe_not_allowed')
        if code == 413:
            return TranscribeTooLargeError('over the upload limit')
        if code == 409:
            return TranscribeHeldError('the file is held')
        if code == 429:
            return TranscribeBusyError(_retry_after_s(response))
        if code >= 500:
            return TranscribeUnreachableError(f'the server answered {code}')
        return TranscribeAnswerError(f'an unexpected answer {code}')

    def _get(self, path: str, **kwargs: Any) -> Callable[[str], Awaitable[httpx.Response]]:
        return lambda token: self._http.get(
            path, headers={'Authorization': f'Bearer {token}'}, **kwargs
        )

    # --- the calls -------------------------------------------------------------------------------

    async def ready(self) -> bool:
        """Whether the server says it is ready (``GET /health/ready``, no sign-in): 200 ready, 503 not."""
        response = await self._guarded(lambda: self._http.get('/health/ready'))
        if response.status_code == 200:
            return True
        if response.status_code == 503:
            return False
        raise self._error(response)

    async def prepare(
        self,
        *,
        filename: str,
        file_size: int,
        content_type: str,
        file_hash: str,
        tag_names: list[str],
    ) -> Prepared:
        """Record the file before its bytes; a live file of this user with the same ``file_hash`` answers
        with its own id and ``is_duplicate``."""
        body = {
            'filename': filename,
            'file_size': file_size,
            'content_type': content_type,
            'file_hash': file_hash,
            'tag_names': tag_names,
        }
        response = await self._authed(
            lambda token: self._http.post(
                '/api/files/prepare', json=body, headers={'Authorization': f'Bearer {token}'}
            )
        )
        if response.status_code != 200:
            raise self._error(response)
        answer = _json(response)
        file_id = _text_field(answer, 'file_id')
        _file_path(file_id)
        return Prepared(file_id, bool(answer.get('is_duplicate')))

    async def upload(self, file_id: str, path: Path, file_hash: str) -> Uploaded:
        """Send the file's bytes for the prepared ``file_id`` (without a language-model summary). The answer's
        id is the one to use from then on: OpenTranscribe removes the record of an upload that failed, and files
        bytes sent for an id it no longer holds under a new one."""
        _file_path(file_id)

        async def attempt(token: str) -> httpx.Response:
            with path.open('rb') as handle:
                return await self._http.post(
                    '/api/files',
                    files={'file': (path.name, handle, CONTENT_TYPE)},
                    headers={
                        'Authorization': f'Bearer {token}',
                        'X-File-ID': file_id,
                        'X-File-Hash': file_hash,
                        'X-Skip-Summary': 'true',
                    },
                    timeout=UPLOAD_TIMEOUT,
                )

        response = await self._authed(attempt)
        if response.status_code != 200:
            raise self._error(response)
        body = _json(response)
        stored_as = _text_field(body, 'uuid')
        _file_path(stored_as)
        return Uploaded(stored_as, _text_field(body, 'status'))

    async def info(self, file_id: str) -> FileInfo | None:
        """Where a file stands; ``None`` when the server shows no such file (never there, in its trash or under a
        takedown). One transcript segment is asked for because ``0`` means all of them."""
        response = await self._authed(self._get(_file_path(file_id), params={'segment_limit': 1}))
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise self._error(response)
        body = _json(response)
        status = _text_field(body, 'status')
        if status not in FILE_STATUSES:
            raise TranscribeAnswerError('a status OpenTranscribe does not define')
        language = body.get('language')
        return FileInfo(
            _text_field(body, 'uuid'),
            status,
            language if isinstance(language, str) else None,
            # OpenTranscribe computes ``imohash`` from the stored bytes; a retried file is pending too, with one
            awaits_upload=status == FILE_PENDING and not body.get('imohash'),
        )

    async def captions(self, file_id: str) -> str | Captions:
        """The WebVTT of a completed file, with speakers named; :attr:`Captions.NOT_READY` while its redaction
        scan runs or its policy cannot be read (409, 503), :attr:`Captions.NONE` when there is none (404)."""
        response = await self._authed(
            self._get(
                _file_path(file_id, '/captions'),
                params={'speaker_placeholder': SPEAKER_PLACEHOLDER},
            )
        )
        if response.status_code == 200:
            if not response.text.lstrip('﻿').startswith('WEBVTT'):
                raise TranscribeAnswerError('captions that are not WebVTT')
            return response.text
        if response.status_code in (409, 503):
            return Captions.NOT_READY
        if response.status_code == 404:
            return Captions.NONE
        raise self._error(response)

    async def delete(self, file_id: str) -> None:
        """Move the file to OpenTranscribe's trash (or destroy an unfinished upload). One that is in the trash
        already, or gone, is no error: :meth:`purge` tells the two apart."""
        await self._delete(_file_path(file_id), 204)

    async def purge(self, file_id: str) -> Purge:
        """Ask for the erasure of a trashed file. It is queued there, so ask again until the answer is
        :attr:`Purge.GONE`: the file's record goes last."""
        accepted = await self._delete(_file_path(file_id, '/purge'), 202)
        return Purge.ACCEPTED if accepted else Purge.GONE

    async def _delete(self, path: str, success: int) -> bool:
        response = await self._authed(
            lambda token: self._http.delete(path, headers={'Authorization': f'Bearer {token}'})
        )
        if response.status_code == success:
            return True
        if response.status_code == 404:
            return False
        if response.status_code == 403:
            raise TranscribeDeleteRefusedError(
                DELETE_SCOPE if _lacks_scope(response) else DELETE_FILE
            )
        raise self._error(response)
