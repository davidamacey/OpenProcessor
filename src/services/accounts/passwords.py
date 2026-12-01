"""Passwords: the policy, Argon2id and one answer for every failure (chapter 13 INTERFACE section 6).

argon2-cffi 25.1.0, https://argon2-cffi.readthedocs.io/en/stable/api.html: ``PasswordHasher()`` with its
defaults (the RFC 9106 low-memory profile, 64 MiB a hash; ``AccountSettings.password_hasher`` carries it so a
test builds the cheapest profile, https://argon2-cffi.readthedocs.io/en/stable/parameters.html), ``verify`` raises ``VerifyMismatchError``
for a wrong password and ``InvalidHashError`` for a stored value that does not parse, and
``check_needs_rehash`` is called after each good sign-in. Every hash and verify runs through
:func:`src.services.accounts.hash_limiter.run_hashing`.

The policy is NIST SP 800-63B-4 section 3.1.1.2: 15 to 256 characters after NFKC normalisation, no
composition rules, and a blocklist: ``src/domain/common_passwords.txt``, one lower-case password a
line. A server with no readable list refuses to accept a new password (503
``password_list_unavailable``): the check fails closed, never open. Signing in does not read the list.
"""

from __future__ import annotations

import logging
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Final

from argon2.exceptions import InvalidHashError, VerificationError

from src.config.accounts import account_settings
from src.domain.access import PASSWORD_MAX_LENGTH, PASSWORD_MIN_LENGTH
from src.services.accounts import AccountRefusalError
from src.services.accounts.hash_limiter import run_hashing


if TYPE_CHECKING:
    from argon2 import PasswordHasher


logger = logging.getLogger(__name__)

COMMON_PASSWORDS_FILE: Final = (
    Path(__file__).resolve().parents[2] / 'domain' / 'common_passwords.txt'
)
_DUMMY_PASSWORD: Final = (
    'a password nobody has chosen, hashed once so a missing account costs a hash'  # nosec B105
)


def _hasher() -> PasswordHasher:
    """The hasher the settings carry."""
    return account_settings().password_hasher


@lru_cache(maxsize=4)
def _dummy_hash_for(hasher: PasswordHasher) -> str:
    """The hash verified when there is nothing real to verify against (made once per hasher)."""
    return hasher.hash(_DUMMY_PASSWORD)


def normalise(password: str) -> str:
    """NFKC, so one password typed on two keyboards is one password."""
    return unicodedata.normalize('NFKC', password)


@lru_cache(maxsize=1)
def _read_common_passwords(path: Path) -> frozenset[str]:
    return frozenset(line for line in path.read_text(encoding='utf-8').splitlines() if line.strip())


def common_passwords() -> frozenset[str]:
    """The blocklist, read once per process; 503 ``password_list_unavailable`` when it cannot be read.

    A failed read is not cached: the file may be put in place while the server runs.
    """
    try:
        return _read_common_passwords(COMMON_PASSWORDS_FILE)
    except (OSError, UnicodeDecodeError) as exc:
        logger.error('common-password list unreadable: %s', type(exc).__name__)
        raise AccountRefusalError(503, 'password_list_unavailable') from None


def check_policy(password: str) -> str:
    """The normalised password when it may be chosen; else 422 with ``password_too_short``,
    ``password_too_long`` or ``password_common``, or 503 when the list cannot be read."""
    normalised = normalise(password)
    if len(normalised) < PASSWORD_MIN_LENGTH:
        raise AccountRefusalError(422, 'password_too_short')
    if len(normalised) > PASSWORD_MAX_LENGTH:
        raise AccountRefusalError(422, 'password_too_long')
    if normalised.casefold() in common_passwords():
        raise AccountRefusalError(422, 'password_common')
    return normalised


def _verify_blocking(stored: str | None, password: str) -> tuple[bool, str | None]:
    """The good-or-not answer and, after a good one with out-of-date parameters, the new hash.

    With nothing to verify against (an unknown email, a pending or disabled account, an account
    with no password) the dummy hash is verified instead, so every failure costs the same.
    """
    hasher = _hasher()
    target = stored or _dummy_hash_for(hasher)
    try:
        hasher.verify(target, password)
    except InvalidHashError:
        logger.error('a stored password hash does not parse')
        return False, None
    except VerificationError:
        return False, None
    if not stored:
        return False, None
    return True, hasher.hash(password) if hasher.check_needs_rehash(stored) else None


async def verify_password(stored: str | None, password: str) -> tuple[bool, str | None]:
    """Whether ``password`` is the stored one, and a new hash to store when the parameters changed."""
    return await run_hashing(_verify_blocking, stored, normalise(password))


async def hash_password(password: str) -> str:
    """The Argon2id hash of a password that already passed :func:`check_policy`."""
    return await run_hashing(_hasher().hash, normalise(password))
