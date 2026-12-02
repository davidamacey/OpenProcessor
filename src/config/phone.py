"""The settings of the phone app's server side (chapter 16 INTERFACE section 12).

The feed's two (:func:`sync_page`, :func:`tombstone_days`) are read where they are used, so a test can set
them; :class:`PhoneSettings` is what the configuration route serves, and holds those two too (one reader
each).

Read through :mod:`src.config.env`, so a value that is set but unusable refuses the start naming the
variable. The addresses a phone is given come from settings only, never from the request's ``Host`` header
(behind nginx that is the proxy's).

Assumed until chapter 13 joins this line: ``OP_PUBLIC_URL`` is read here; once ``account_settings()`` is
merged its ``public_origin`` replaces :func:`_public_origin` (one reader of that variable).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Self
from urllib.parse import urlsplit

from src.config.env import EnvError, env_int, env_optional_str, env_path
from src.config.library_secrets import cropwright_port
from src.config.settings import get_settings


if TYPE_CHECKING:
    from pathlib import Path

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
DEFAULT_UPLOAD_EXPIRE_HOURS: Final = 72
DEFAULT_UPLOAD_ROOT: Final = '/data/store/phone-uploads'
CACHE_CAP_DEFAULT_BYTES: Final = 2_000_000_000
"""The default cap of the phone's picture cache, served so the app does not fix it."""


def sync_page() -> int:
    """Marks of one kind in a page of the feed (one short transaction each)."""
    return env_int(SYNC_PAGE_ENV, SYNC_PAGE_DEFAULT, minimum=1, maximum=10_000)


def tombstone_days() -> int:
    """Days a device may stay away before the prune may take the tombstones it has not read."""
    return env_int(TOMBSTONE_DAYS_ENV, TOMBSTONE_DAYS_DEFAULT, minimum=1, maximum=3_650)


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

    @classmethod
    def from_env(cls) -> Self:
        """``OP_PHONE_SYNC_PAGE``, ``OP_PHONE_TOMBSTONE_DAYS``, ``OP_PHONE_UPLOAD_MAX_BYTES`` (default the
        served ingest upload limit), ``OP_PHONE_UPLOAD_EXPIRE_H``, ``OP_PHONE_UPLOAD_ROOT``,
        ``OP_PHONE_UPLOAD_PUBLIC_URL`` (an origin), ``OP_PUBLIC_URL`` and ``PHONE_UPLOAD_PORT``."""
        public = _public_origin()
        server = (
            f'http://{LOOPBACK}:{cropwright_port()}'
            if public is None
            else _origin_text(public[0], public[1], public[2])
        )
        return cls(
            sync_page=sync_page(),
            tombstone_days=tombstone_days(),
            upload_max_bytes=env_int(
                'OP_PHONE_UPLOAD_MAX_BYTES',
                get_settings().max_file_size_mb * 1024 * 1024,
                minimum=1,
            ),
            upload_expire_hours=env_int(
                'OP_PHONE_UPLOAD_EXPIRE_H', DEFAULT_UPLOAD_EXPIRE_HOURS, minimum=1
            ),
            upload_root=env_path('OP_PHONE_UPLOAD_ROOT', DEFAULT_UPLOAD_ROOT),
            server_url=server,
            upload_base_url=_upload_origin(public) + UPLOAD_PATH,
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
