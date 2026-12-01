"""Making the secret of an API key and the digest the database keeps (chapter 13, INTERFACE section 6).

A key is ``op_<prefix>_<secret>``: an 8-character prefix drawn from ``[a-z0-9]`` and a secret of 32 random
bytes as 64 hex digits (``secrets.token_hex``; Python's ``secrets`` module is the CSPRNG for tokens,
https://docs.python.org/3/library/secrets.html), so a key splits by fixed length. The database holds the
SHA-256 of the secret, enough for a value with 256 bits of entropy (OWASP REST Security Cheat Sheet, API
keys: a high-entropy secret needs no slow hash). A key is looked up by that digest through a unique index,
so no constant-time comparison (``hmac.compare_digest``) is needed and none is written.

The trainer image carries this module (it is domain code), so it imports only the standard library and
``src.domain.access``.
"""

from __future__ import annotations

import hashlib
import secrets
import string
from dataclasses import dataclass, field
from typing import Final

from src.domain.access import API_KEY_PREFIX, API_KEY_PREFIX_LENGTH


_PREFIX_ALPHABET: Final = string.ascii_lowercase + string.digits


@dataclass(frozen=True, slots=True)
class NewSecret:
    """A key just generated: ``raw`` is the one string a person or a service holds (never printed)."""

    prefix: str
    raw: str = field(repr=False)
    digest: bytes = field(repr=False)


def secret_digest(secret: str) -> bytes:
    """What ``api_keys.secret_sha256`` holds: the SHA-256 of the secret part of a key."""
    return hashlib.sha256(secret.encode()).digest()


def new_secret() -> NewSecret:
    """A fresh key and the digest of its secret part."""
    prefix = ''.join(secrets.choice(_PREFIX_ALPHABET) for _ in range(API_KEY_PREFIX_LENGTH))
    secret = secrets.token_hex(32)
    return NewSecret(prefix, f'{API_KEY_PREFIX}{prefix}_{secret}', secret_digest(secret))
