"""The connection to the person's own OpenTranscribe server (chapter 14): address and credential.

``OP_TRANSCRIBE_URL`` empty means not connected. The credential is one of two, and the token wins when both
are set:

* a service token (OpenTranscribe 0.8.0 and later, scopes ``media:submit``, ``media:read`` and ``media:delete``),
  read from the file ``OP_TRANSCRIBE_TOKEN_FILE`` names (the Docker secrets ``_FILE`` convention,
  https://docs.docker.com/compose/how-tos/use-secrets/): never from an environment value;
* a dedicated OpenTranscribe user (older servers), whose password is read from the file
  ``OP_TRANSCRIBE_PASSWORD_FILE`` names (default ``/run/secrets/op_transcribe/password``, the file
  ``secrets/transcribe/password`` as the containers see it): never from an environment value.

Neither lands in a revisioned config document or the database, and neither appears in a log line or an error
(``SecretStr``). A URL with no credential does not stop the start; the connection then says in words which
variable is missing (``missing``). A token or password file that is named and cannot be read stops with an
``EnvError``; the default password file that is absent only means no password.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

from pydantic import SecretStr

from src.config.env import EnvError, env_str


URL_ENV = 'OP_TRANSCRIBE_URL'
USERNAME_ENV = 'OP_TRANSCRIBE_USERNAME'
PASSWORD_FILE_ENV = 'OP_TRANSCRIBE_PASSWORD_FILE'  # nosec B105  the variable's name
TOKEN_FILE_ENV = 'OP_TRANSCRIBE_TOKEN_FILE'  # nosec B105  the variable's name
DEFAULT_PASSWORD_FILE = '/run/secrets/op_transcribe/password'  # nosec B105  a path, not a password


@dataclass(frozen=True)
class TranscribeSettings:
    url: str
    username: str = ''
    password: SecretStr = field(repr=False, default=SecretStr(''))
    token: SecretStr = field(repr=False, default=SecretStr(''))

    @classmethod
    def from_env(cls) -> Self:
        """The variables; the token file is read only when an address is set.

        Raises:
            EnvError: ``OP_TRANSCRIBE_URL`` is set and is not a plain http(s) address with a host (a user name
                or password inside the address is refused, so a credential never travels in a URL); or
                ``OP_TRANSCRIBE_TOKEN_FILE`` or ``OP_TRANSCRIBE_PASSWORD_FILE`` names a file that cannot be
                read or is empty.
        """
        url = env_str(URL_ENV).rstrip('/')
        file_text = login_text = ''
        if url:
            _check_url(url)
            file_text = _read_token(env_str(TOKEN_FILE_ENV))
            login_text = _read_password(env_str(PASSWORD_FILE_ENV))
        return cls(
            url=url,
            username=env_str(USERNAME_ENV),
            password=SecretStr(login_text),
            token=SecretStr(file_text),
        )

    @property
    def uses_token(self) -> bool:
        """Whether calls carry the service token (it wins over a user name and password)."""
        return bool(self.token.get_secret_value())

    @property
    def configured(self) -> bool:
        """Whether an address is set at all (the user and password may still be missing: see :meth:`missing`)."""
        return bool(self.url)

    def missing(self) -> str | None:
        """The name of the first variable a connection needs and lacks, or ``None``."""
        if not self.url:
            return URL_ENV
        if self.uses_token:
            return None
        if not self.username:
            return USERNAME_ENV
        if not self.password.get_secret_value():
            return PASSWORD_FILE_ENV
        return None

    @property
    def config_id(self) -> str:
        """SHA-256 of the address and the user (or, with a token, a digest of it, so a rotated token is tried at
        once): it changes when either does, and never holds the password or the token."""
        who = (
            'token:' + hashlib.sha256(self.token.get_secret_value().encode()).hexdigest()
            if self.uses_token
            else self.username
        )
        return hashlib.sha256(f'{self.url}\n{who}'.encode()).hexdigest()


def _read_token(path: str) -> str:
    """The token in the file ``path`` names, trimmed; ``''`` when no file is named."""
    return _read_secret(TOKEN_FILE_ENV, path, strip=None) if path else ''


def _read_password(path: str) -> str:
    """The password in the file ``path`` names, or in the default file when none is named (absent is no
    password). Only the line ending an editor adds is removed: a password may begin or end with a space."""
    if path:
        return _read_secret(PASSWORD_FILE_ENV, path, strip='\r\n')
    try:
        return Path(DEFAULT_PASSWORD_FILE).read_text(encoding='utf-8').rstrip('\r\n')
    except FileNotFoundError:
        return ''
    except OSError as exc:
        raise EnvError(
            PASSWORD_FILE_ENV, DEFAULT_PASSWORD_FILE, f'cannot be read ({exc.strerror})'
        ) from None


def _read_secret(variable: str, path: str, *, strip: str | None) -> str:
    try:
        text = Path(path).read_text(encoding='utf-8').strip(strip)
    except OSError as exc:
        raise EnvError(variable, path, f'cannot be read ({exc.strerror})') from None
    if not text.strip():
        raise EnvError(variable, path, 'is empty')
    return text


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
            f'must not hold a user name or password; use {USERNAME_ENV} and {PASSWORD_FILE_ENV}',
        )
    if parts.query or parts.fragment:
        raise EnvError(
            URL_ENV, '<hidden>', 'must be the server address only, with no query or fragment'
        )
