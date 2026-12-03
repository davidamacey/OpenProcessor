"""The connection to the person's own OpenTranscribe server (chapter 14): address, user and password.

``OP_TRANSCRIBE_URL`` empty means not connected. The user is a dedicated OpenTranscribe user whose password
is set here in ``.env`` and nowhere else: it never lands in a revisioned config document or the database,
and it never appears in a log line or an error (``SecretStr``). A URL with no user name or password does not
stop the start; the connection then says in words which variable is missing (``missing``).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Self
from urllib.parse import urlsplit

from pydantic import SecretStr

from src.config.env import EnvError, env_str


URL_ENV = 'OP_TRANSCRIBE_URL'
USERNAME_ENV = 'OP_TRANSCRIBE_USERNAME'
PASSWORD_ENV = 'OP_TRANSCRIBE_PASSWORD'  # nosec B105  the variable's name


@dataclass(frozen=True)
class TranscribeSettings:
    url: str
    username: str
    password: SecretStr = field(repr=False, default=SecretStr(''))

    @classmethod
    def from_env(cls) -> Self:
        """The three variables.

        Raises:
            EnvError: ``OP_TRANSCRIBE_URL`` is set and is not a plain http(s) address with a host (a user name
                or password inside the address is refused, so a credential never travels in a URL).
        """
        url = env_str(URL_ENV).rstrip('/')
        if url:
            _check_url(url)
        return cls(
            url=url,
            username=env_str(USERNAME_ENV),
            password=SecretStr(env_str(PASSWORD_ENV)),
        )

    @property
    def configured(self) -> bool:
        """Whether an address is set at all (the user and password may still be missing: see :meth:`missing`)."""
        return bool(self.url)

    def missing(self) -> str | None:
        """The name of the first variable a connection needs and lacks, or ``None``."""
        if not self.url:
            return URL_ENV
        if not self.username:
            return USERNAME_ENV
        if not self.password.get_secret_value():
            return PASSWORD_ENV
        return None

    @property
    def config_id(self) -> str:
        """SHA-256 of the address and the user name: it changes when either does, and never holds the password."""
        return hashlib.sha256(f'{self.url}\n{self.username}'.encode()).hexdigest()


def _check_url(url: str) -> None:
    try:
        parts = urlsplit(url)
        _port = parts.port  # a bad port raises ValueError here, not later
    except ValueError:
        raise EnvError(URL_ENV, '<hidden>', 'is not a valid address') from None
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        raise EnvError(URL_ENV, '<hidden>', 'must be an http or https address with a host')
    if '@' in parts.netloc:
        raise EnvError(
            URL_ENV,
            '<hidden>',
            f'must not hold a user name or password; use {USERNAME_ENV} and {PASSWORD_ENV}',
        )
    if parts.query or parts.fragment:
        raise EnvError(
            URL_ENV, '<hidden>', 'must be the server address only, with no query or fragment'
        )
