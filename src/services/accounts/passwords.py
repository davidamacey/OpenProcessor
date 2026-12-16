"""Passwords: the policy, Argon2id and one answer for every failure (chapter 13 INTERFACE section 6).

argon2-cffi 25.1.0, https://argon2-cffi.readthedocs.io/en/stable/api.html: ``PasswordHasher()`` with its
defaults (the RFC 9106 low-memory profile, 64 MiB a hash; ``AccountSettings.password_hasher`` carries it so a
test builds the cheapest profile, https://argon2-cffi.readthedocs.io/en/stable/parameters.html), ``verify`` raises ``VerifyMismatchError``
for a wrong password and ``InvalidHashError`` for a stored value that does not parse, and
``check_needs_rehash`` is called after each good sign-in. Every hash and verify runs through
:func:`src.services.accounts.hash_limiter.run_hashing`.

The policy follows NIST SP 800-63B-4 section 3.1.1.2: the shortest length, a server setting (default 8; a public
install raises it to 15) to 256 characters after NFKC normalisation, no composition rules, and an
optional blocklist: ``src/domain/common_passwords.txt``, one lower-case password a line. With no
such file there is no blocklist (the start says so once); a file that is there is always applied.
Signing in does not read the list.
"""

from __future__ import annotations

import logging
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Final

from argon2.exceptions import InvalidHashError, VerificationError

from src.config.accounts import account_settings
from src.domain.access import PASSWORD_MAX_LENGTH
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
    """The blocklist, read once per process; empty when there is no list file.

    A list that is absent is not cached: the file may be put in place while the server runs. A list
    that exists but cannot be read still raises: it was meant to apply, so the check does not open.
    """
    if not COMMON_PASSWORDS_FILE.is_file():
        return frozenset()
    return _read_common_passwords(COMMON_PASSWORDS_FILE)


def log_blocklist_state() -> None:
    """Say once, at start, that new passwords are not checked against a common-password list."""
    if not COMMON_PASSWORDS_FILE.is_file():
        logger.warning('no common-password list; set one for a public install')


def check_policy(password: str, min_length: int) -> str:
    """The normalised password when it may be chosen; else 422 with ``password_too_short``,
    ``password_too_long`` or ``password_common``. ``min_length`` is the server setting the route read."""
    normalised = normalise(password)
    if len(normalised) < min_length:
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
