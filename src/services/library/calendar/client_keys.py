"""The calendar secrets: the Fernet keys that seal a refresh token and the owner's Google client.

``token_key`` (in ``OP_LIBRARY_SECRETS_DIR``) holds Fernet keys, one per line, newest first. A refresh
token is sealed with ``MultiFernet`` (https://cryptography.io/en/latest/fernet/#cryptography.fernet.MultiFernet):
it encrypts with the first key and decrypts with any, so a rotation is a new line on top. The account
row keeps the sealed token and ``secret_key_id``, the fingerprint of the key that sealed it (the first
16 hex characters of the SHA-256 of the key line). Fernet is AES-128-CBC with HMAC-SHA256 under one
128-bit signing key and one 128-bit encryption key; the token carries its own timestamp and IV.

Fail closed: a missing, unreadable or malformed key file refuses the operation (:class:`TokenKeyError`);
a token no key opens (a database restored without the key file, a key removed) is
:class:`UnreadableSecretError`, and the caller sets the account to ``needs_reauth``. No message here ever
carries a key, a token or a ciphertext.

The functions read files and are blocking: an async caller runs them in a thread.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

from src.config.library_secrets import CLIENT_FILE, TOKEN_KEY_FILE, library_secrets_dir


if TYPE_CHECKING:
    from pathlib import Path

MAX_SECRET_FILE_BYTES = 64 * 1024
KEY_ID_LENGTH = 16
_GOOGLE_HOSTS = ('https://accounts.google.com/', 'https://oauth2.googleapis.com/')


class TokenKeyError(RuntimeError):
    """The key file is missing, unreadable or holds no valid Fernet key."""


class UnreadableSecretError(RuntimeError):
    """No key in the key file opens the sealed secret."""


class GoogleClientError(RuntimeError):
    """The Google client file is present but not a usable client."""


@dataclass(frozen=True)
class Sealed:
    """A refresh token as stored: the ciphertext and the fingerprint of the key that sealed it."""

    ciphertext: bytes
    key_id: str


@dataclass(frozen=True)
class GoogleClient:
    """The owner's OAuth client, in the Google client-secrets layout the flow reads."""

    config: dict[str, Any]
    client_type: str

    @property
    def parameters(self) -> dict[str, Any]:
        params: dict[str, Any] = self.config[self.client_type]
        return params


def key_fingerprint(key: bytes) -> str:
    """The first 16 hex characters of the SHA-256 of ``key`` (a key line, newline stripped)."""
    return hashlib.sha256(key).hexdigest()[:KEY_ID_LENGTH]


def _read_regular_file(path: Path) -> bytes | None:
    """The file's bytes, or ``None`` when it is absent, a symlink, not a regular file, empty or
    larger than :data:`MAX_SECRET_FILE_BYTES`."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if not 0 < path.stat().st_size <= MAX_SECRET_FILE_BYTES:
            return None
        return path.read_bytes()
    except OSError:
        return None


def load_keys() -> list[bytes]:
    """The key lines of ``token_key``, newest first.

    Raises:
        TokenKeyError: the file is missing or unreadable, or a line is not a Fernet key.
    """
    raw = _read_regular_file(library_secrets_dir() / TOKEN_KEY_FILE)
    if raw is None:
        raise TokenKeyError('the calendar token key file is missing or unreadable')
    keys = [line.strip() for line in raw.splitlines() if line.strip()]
    if not keys:
        raise TokenKeyError('the calendar token key file holds no key')
    for key in keys:
        try:
            Fernet(key)
        except (ValueError, TypeError):
            raise TokenKeyError(
                'a line of the calendar token key file is not a Fernet key'
            ) from None
    return keys


def _fernet(keys: list[bytes]) -> MultiFernet:
    return MultiFernet([Fernet(k) for k in keys])


def seal(secret: str) -> Sealed:
    """Encrypt ``secret`` with the newest key.

    Raises:
        TokenKeyError: the key file cannot be used.
    """
    keys = load_keys()
    return Sealed(_fernet(keys).encrypt(secret.encode()), key_fingerprint(keys[0]))


def unseal(ciphertext: bytes) -> str:
    """The secret in ``ciphertext``, opened by any key of the file.

    Raises:
        TokenKeyError: the key file cannot be used.
        UnreadableSecretError: no key opens the ciphertext.
    """
    try:
        return _fernet(load_keys()).decrypt(bytes(ciphertext)).decode()
    except InvalidToken:
        raise UnreadableSecretError(
            'no key of the calendar token key file opens the secret'
        ) from None


def _valid_client(parameters: Any) -> bool:
    if not isinstance(parameters, dict):
        return False
    if not all(isinstance(parameters.get(k), str) and parameters[k] for k in _REQUIRED):
        return False
    return all(str(parameters[k]).startswith(_GOOGLE_HOSTS) for k in ('auth_uri', 'token_uri'))


_REQUIRED = ('client_id', 'client_secret', 'auth_uri', 'token_uri')


def read_google_client() -> GoogleClient | None:
    """The owner's client from ``google_oauth_client.json``, or ``None`` when there is no such file.

    The client secret of a Desktop app is not confidential (Google's native-app page), but the file
    is still read from the read-only secrets mount and never served.

    Raises:
        GoogleClientError: the file exists but is not a Google client (not JSON, no ``installed`` or
            ``web`` block, a missing field, or an authorisation or token address that is not Google's).
    """
    raw = _read_regular_file(library_secrets_dir() / CLIENT_FILE)
    if raw is None:
        return None
    try:
        config = json.loads(raw)
    except ValueError:
        raise GoogleClientError('the Google client file is not JSON') from None
    for client_type in ('installed', 'web'):
        if isinstance(config, dict) and client_type in config:
            if not _valid_client(config[client_type]):
                raise GoogleClientError(
                    'the Google client file lacks a field or names a non-Google address'
                )
            return GoogleClient({client_type: config[client_type]}, client_type)
    raise GoogleClientError('the Google client file has no "installed" or "web" client')


def google_client_configured() -> bool:
    """Whether a usable client file is in place (what the accounts list reports)."""
    try:
        return read_google_client() is not None
    except GoogleClientError:
        return False
