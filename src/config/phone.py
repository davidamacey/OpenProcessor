"""The settings of the phone app's server side (chapter 16 INTERFACE section 12).

Each variable has one reader. The feed's two (:func:`sync_page`, :func:`tombstone_days`) and the upload
service's four (:func:`upload_max_bytes`, :func:`upload_expire_hours`, :func:`upload_root`,
:func:`processing_max_pending`) are read where
they are used, so a test can set them; :class:`PhoneSettings` is what the configuration route serves, and
holds the same values (it calls those readers).

``OP_PHONE_UPLOAD_MAX_BYTES`` defaults to 4 GiB so a long phone video backs up (tus resumes it chunk by
chunk; the person's storage quota still bounds the total); a larger file is refused at creation. ``OP_PHONE_UPLOAD_EXPIRE_H``
is how long an unfinished upload may sit before the daily sweep removes it. ``OP_PHONE_UPLOAD_ROOT`` is
the folder tusd writes to and the Rust front's ``adopt_upload`` reads from; it is on the same volume as
the landing folder, so the move is a rename.

Read through :mod:`src.config.env`, so a value that is set but unusable refuses the start naming the
variable. The addresses a phone is given come from settings only, never from the request's ``Host`` header
(behind nginx that is the proxy's).

Assumed until chapter 13 joins this line: ``OP_PUBLIC_URL`` is read here; once ``account_settings()`` is
merged its ``public_origin`` replaces :func:`_public_origin` (one reader of that variable).
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Self
from urllib.parse import urlsplit

from src.config.env import EnvError, env_bool, env_int, env_optional_str, env_str
from src.config.library_secrets import cropwright_port


PUBLIC_URL_VAR: Final = 'OP_PUBLIC_URL'
UPLOAD_PUBLIC_URL_VAR: Final = 'OP_PHONE_UPLOAD_PUBLIC_URL'
UPLOAD_PORT_VAR: Final = 'PHONE_UPLOAD_PORT'
DEFAULT_UPLOAD_PORT: Final = 4617
UPLOAD_PATH: Final = '/phone/v1/uploads/'
LOOPBACK: Final = '127.0.0.1'
SYNC_PAGE_ENV: Final = 'OP_PHONE_SYNC_PAGE'
SYNC_PAGE_DEFAULT: Final = 1_000
TOMBSTONE_DAYS_ENV: Final = 'OP_PHONE_TOMBSTONE_DAYS'
TOMBSTONE_DAYS_DEFAULT: Final = 60
UPLOAD_MAX_BYTES_VAR: Final = 'OP_PHONE_UPLOAD_MAX_BYTES'
UPLOAD_MAX_BYTES_DEFAULT: Final = 4 * 1024**3
UPLOAD_EXPIRE_H_VAR: Final = 'OP_PHONE_UPLOAD_EXPIRE_H'
UPLOAD_ROOT_VAR: Final = 'OP_PHONE_UPLOAD_ROOT'
PROCESSING_MAX_PENDING_VAR: Final = 'OP_PHONE_PROCESSING_MAX_PENDING'
PROCESSING_MAX_PENDING_DEFAULT: Final = 2_000
PROCESSING_MAX_PENDING_RANGE: Final = (50, 100_000)
HINTS_VAR: Final = 'OP_PHONE_HINTS'
TITLE_DRAFTS_VAR: Final = 'OP_PHONE_TITLE_DRAFTS'
LOCAL_CA_VAR: Final = 'OP_TLS_LOCAL_CA'
LOCAL_CA_PIN_VAR: Final = 'OP_TLS_PIN_SHA256'
LOCAL_CA_PATH: Final = '/trust/ca.pem'
"""Where the web app's nginx serves the public certificate of the install's own authority."""
DEFAULT_UPLOAD_EXPIRE_HOURS: Final = 72
MAX_UPLOAD_EXPIRE_HOURS: Final = 24 * 365
DEFAULT_UPLOAD_ROOT: Final = '/data/store/phone-uploads'
CACHE_CAP_DEFAULT_BYTES: Final = 2_000_000_000
"""The default cap of the phone's picture cache, served so the app does not fix it."""


def sync_page() -> int:
    """Marks of one kind in a page of the feed (one short transaction each)."""
    return env_int(SYNC_PAGE_ENV, SYNC_PAGE_DEFAULT, minimum=1, maximum=10_000)


def tombstone_days() -> int:
    """Days a device may stay away before the prune may take the tombstones it has not read."""
    return env_int(TOMBSTONE_DAYS_ENV, TOMBSTONE_DAYS_DEFAULT, minimum=1, maximum=3_650)


def hints_enabled() -> bool:
    """Whether the server keeps what a phone read in a photo (default on)."""
    return env_bool(HINTS_VAR, True)


def title_drafts_enabled() -> bool:
    """Whether the server takes title drafts from phones (default on; a draft is only a suggestion until a
    person uses it)."""
    return env_bool(TITLE_DRAFTS_VAR, True)


def local_ca_pin() -> str | None:
    """``OP_TLS_PIN_SHA256``: the base64 of a 32-byte SHA-256, or ``None`` when unset or empty."""
    raw = env_optional_str(LOCAL_CA_PIN_VAR)
    if raw is None:
        return None
    try:
        digest = base64.b64decode(raw, validate=True)
    except ValueError as exc:
        raise EnvError(LOCAL_CA_PIN_VAR, raw, 'expected the base64 of a SHA-256') from exc
    if len(digest) != hashlib.sha256().digest_size:
        raise EnvError(LOCAL_CA_PIN_VAR, raw, 'expected the base64 of a 32-byte SHA-256')
    return raw


def upload_max_bytes() -> int:
    """The largest file a phone may upload, in bytes (default 4 GiB)."""
    return env_int(UPLOAD_MAX_BYTES_VAR, UPLOAD_MAX_BYTES_DEFAULT, minimum=1)


def upload_expire_hours() -> int:
    """Hours after which an unfinished upload is removed (default 72)."""
    return env_int(
        UPLOAD_EXPIRE_H_VAR,
        DEFAULT_UPLOAD_EXPIRE_HOURS,
        minimum=1,
        maximum=MAX_UPLOAD_EXPIRE_HOURS,
    )


def processing_max_pending() -> int:
    """The most uploads of one library the server may hold accepted and not finished (default 2,000); an upload
    created at or above it is refused with 503 ``processing_backlog``."""
    low, high = PROCESSING_MAX_PENDING_RANGE
    return env_int(
        PROCESSING_MAX_PENDING_VAR, PROCESSING_MAX_PENDING_DEFAULT, minimum=low, maximum=high
    )


def upload_root() -> Path:
    """The folder of tusd's files; an absolute path."""
    raw = env_str(UPLOAD_ROOT_VAR, DEFAULT_UPLOAD_ROOT).strip()
    path = Path(raw)
    if not path.is_absolute() or '..' in path.parts:
        raise EnvError(UPLOAD_ROOT_VAR, raw, 'expected an absolute path with no ..')
    return path


def _origin(name: str, value: str) -> tuple[str, str, int | None]:
    """``(scheme, host as written in a URL, port)`` of an address that must be ``http(s)://host[:port]``."""
    parts = urlsplit(value)
    try:
        port = parts.port
    except ValueError as exc:
        raise EnvError(name, value, 'the port is not a number') from exc
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        raise EnvError(
            name, value, 'must be an http or https address such as https://photos.example.org'
        )
    host = f'[{parts.hostname}]' if ':' in parts.hostname else parts.hostname
    return parts.scheme, host, port


def _origin_text(scheme: str, host: str, port: int | None) -> str:
    return f'{scheme}://{host}' if port is None else f'{scheme}://{host}:{port}'


def _public_origin() -> tuple[str, str, int | None] | None:
    raw = env_optional_str(PUBLIC_URL_VAR)
    return None if raw is None else _origin(PUBLIC_URL_VAR, raw)


@dataclass(frozen=True)
class PhoneSettings:
    sync_page: int
    tombstone_days: int
    upload_max_bytes: int
    upload_expire_hours: int
    upload_root: Path
    server_url: str
    """The address people use (``OP_PUBLIC_URL``'s origin); Cropwright on loopback when it is not set."""
    upload_base_url: str
    """Where a phone sends uploads: the base of the upload service, with its path."""
    hints: bool
    """Whether the server keeps the readings a phone made of its photos (``OP_PHONE_HINTS``)."""
    title_drafts: bool
    """Whether the server takes title drafts from phones (``OP_PHONE_TITLE_DRAFTS``)."""
    local_ca: bool
    """Whether the certificate is signed by the install's own authority (``OP_TLS_LOCAL_CA``, written by the
    installer): a phone must then trust that authority once."""
    pin: str | None
    """The base64 SHA-256 of the served certificate's public key (``OP_TLS_PIN_SHA256``, written with
    ``OP_TLS_LOCAL_CA``): the code carries it so a phone trusts this server with nothing installed."""

    @classmethod
    def from_env(cls) -> Self:
        """``OP_PHONE_SYNC_PAGE``, ``OP_PHONE_TOMBSTONE_DAYS``, ``OP_PHONE_UPLOAD_MAX_BYTES`` (default
        4 GiB), ``OP_PHONE_UPLOAD_EXPIRE_H``, ``OP_PHONE_UPLOAD_ROOT``,
        ``OP_PHONE_UPLOAD_PUBLIC_URL`` (an origin), ``OP_PUBLIC_URL``, ``PHONE_UPLOAD_PORT``,
        ``OP_PHONE_HINTS``, ``OP_PHONE_TITLE_DRAFTS`` and ``OP_TLS_LOCAL_CA``."""
        public = _public_origin()
        local_ca = env_bool(LOCAL_CA_VAR, False)
        server = (
            f'http://{LOOPBACK}:{cropwright_port()}'
            if public is None
            else _origin_text(public[0], public[1], public[2])
        )
        return cls(
            sync_page=sync_page(),
            tombstone_days=tombstone_days(),
            upload_max_bytes=upload_max_bytes(),
            upload_expire_hours=upload_expire_hours(),
            upload_root=upload_root(),
            server_url=server,
            upload_base_url=_upload_origin(public) + UPLOAD_PATH,
            hints=hints_enabled(),
            title_drafts=title_drafts_enabled(),
            local_ca=local_ca,
            pin=local_ca_pin() if local_ca else None,
        )


def _upload_origin(public: tuple[str, str, int | None] | None) -> str:
    named = env_optional_str(UPLOAD_PUBLIC_URL_VAR)
    if named is not None:
        scheme, host, port = _origin(UPLOAD_PUBLIC_URL_VAR, named)
        return _origin_text(scheme, host, port)
    port = env_int(UPLOAD_PORT_VAR, DEFAULT_UPLOAD_PORT, minimum=1, maximum=65_535)
    if public is None:
        return _origin_text('http', LOOPBACK, port)
    return _origin_text('https', public[1], port)
