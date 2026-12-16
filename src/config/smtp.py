"""The mail account share emails are sent from (chapter 15 INTERFACE section 13), read from the environment.

Unset (``OP_SMTP_HOST`` empty): no email is written and none is sent. A half-set account (a setting without the
host, a host without a sender) is refused at start with the variable named. The password is read from the
file ``OP_SMTP_PASSWORD_FILE`` names (a read-only mount of the periodic worker, the one process that sends; the API
never reads it), when the sender needs it, never from the environment and never stored in the database.

``security`` is ``starttls`` (default, port 587), ``tls`` (port 465, TLS from the first byte) or ``none`` (port 25).
``none`` is only for a mail server on this host or this network: a literal public address is refused here, and a
name is resolved and judged before every connection (``src.services.sharing.email.send``).

Python's ``smtplib``: https://docs.python.org/3/library/smtplib.html.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from email.utils import parseaddr
from functools import lru_cache
from pathlib import Path
from typing import Final, Literal, get_args

from src.config.env import EnvError, env_choice, env_int, env_optional_str, env_str


HOST_VAR: Final = 'OP_SMTP_HOST'
PORT_VAR: Final = 'OP_SMTP_PORT'
SECURITY_VAR: Final = 'OP_SMTP_SECURITY'
USERNAME_VAR: Final = 'OP_SMTP_USERNAME'
FROM_VAR: Final = 'OP_SMTP_FROM'
PASSWORD_FILE_VAR: Final = 'OP_SMTP_PASSWORD_FILE'
DEFAULT_PASSWORD_FILE: Final = '/run/secrets/op_smtp/password'  # nosec B105  a path, not a secret

Security = Literal['starttls', 'tls', 'none']
SECURITY_CHOICES: Final[tuple[Security, ...]] = get_args(Security)
DEFAULT_PORTS: Final[dict[str, int]] = {'starttls': 587, 'tls': 465, 'none': 25}
_OTHER_VARS: Final = (PORT_VAR, SECURITY_VAR, USERNAME_VAR, FROM_VAR)


def literal_host_is_private(host: str) -> bool | None:
    """Whether a literal address is loopback or private; ``None`` when ``host`` is a name, not an address.
    ``localhost`` counts as loopback and a name with no dot is a service of this compose network."""
    bare = host.strip('[]')
    if bare.lower() == 'localhost':
        return True
    try:
        address = ipaddress.ip_address(bare)
    except ValueError:
        return True if '.' not in bare else None
    return address.is_loopback or address.is_private


@dataclass(frozen=True)
class SmtpSettings:
    """The mail account, read once."""

    host: str
    port: int
    security: Security
    username: str | None
    sender: str
    password_file: Path = field(default=Path(DEFAULT_PASSWORD_FILE))

    @classmethod
    def from_env(cls) -> SmtpSettings | None:
        """The account, or ``None`` when ``OP_SMTP_HOST`` is unset."""
        host = env_optional_str(HOST_VAR)
        if host is None:
            stray = next((v for v in _OTHER_VARS if env_optional_str(v) is not None), None)
            if stray is not None:
                raise EnvError(
                    HOST_VAR, '', f'must be set, or {stray} cleared: a mail account needs a host'
                )
            return None
        if not is_plain_host(host):
            raise EnvError(HOST_VAR, host, 'must be a host name or address, nothing else')
        security = env_choice(SECURITY_VAR, SECURITY_CHOICES, 'starttls')
        sender = env_optional_str(FROM_VAR)
        if sender is None or not is_address(sender):
            raise EnvError(
                FROM_VAR, sender or '', 'must be the sender address, such as photos@example.test'
            )
        username = env_optional_str(USERNAME_VAR)
        password_file = Path(env_str(PASSWORD_FILE_VAR, DEFAULT_PASSWORD_FILE))
        if security == 'none' and literal_host_is_private(host) is False:
            raise EnvError(
                SECURITY_VAR,
                'none',
                f'is only for a mail server on this network; {host} is a public address',
            )
        return cls(
            host=host,
            port=env_int(PORT_VAR, DEFAULT_PORTS[security], minimum=1, maximum=65535),
            security=security,
            username=username,
            sender=sender,
            password_file=password_file,
        )

    def password(self) -> str | None:
        """The password from its file; ``None`` when no user name is set (an open relay on this network)."""
        if self.username is None:
            return None
        try:
            text = self.password_file.read_text(encoding='utf-8').strip()
        except OSError as exc:
            raise EnvError(
                PASSWORD_FILE_VAR, str(self.password_file), f'cannot be read ({exc.strerror})'
            ) from None
        if not text:
            raise EnvError(PASSWORD_FILE_VAR, str(self.password_file), 'is empty')
        return text


def is_plain_host(value: str) -> bool:
    """Whether ``value`` is a host name or address and nothing else (no space, path or user part)."""
    return not any(c in value for c in ' \t\r\n/@')


def is_address(value: str) -> bool:
    """Whether ``value`` is a sender address such as ``photos@example.test`` (``Name <a@b>`` too)."""
    if any(c in value for c in '\r\n'):
        return False
    _, address = parseaddr(value)
    local, _, domain = address.partition('@')
    return bool(local and domain)


@lru_cache(maxsize=1)
def smtp_settings() -> SmtpSettings | None:
    """The account of this process, read once (a test clears the cache); ``None`` when none is set."""
    return SmtpSettings.from_env()
