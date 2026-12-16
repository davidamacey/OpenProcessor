"""The mail account share emails are sent from (chapter 15 INTERFACE section 13).

The account is the ``email`` section of the server settings (Settings, Server settings, Email): the mail server, port,
security, user name and sender. The route or task that sends reads the section once and passes it down
(:func:`smtp_account`). A host that is not set means email is off: none is written and none is sent. A half-set
account (a field without the host, a host without a sender) is refused when the section is saved, never at start. The
password is read from the file ``OP_SMTP_PASSWORD_FILE`` names (a read-only mount of the periodic worker, the one
process that sends; the API never reads it), when the sender needs it, never from the environment and never stored in
the database. A user name whose password file cannot be read turns email off, with a served reason
(:func:`mail_off_reason`), instead of failing every send.

``security`` is ``starttls`` (default, port 587), ``tls`` (port 465, TLS from the first byte) or ``none`` (port 25).
``none`` is only for a mail server on this host or this network: a literal public address is refused when the section
is saved, and a name is resolved and judged before every connection (``src.services.sharing.email.send``).

Python's ``smtplib``: https://docs.python.org/3/library/smtplib.html.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from email.utils import parseaddr
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from src.config.env import EnvError, env_str


if TYPE_CHECKING:
    from src.schemas.curation.admin_settings import EmailSettings

PASSWORD_FILE_VAR: Final = 'OP_SMTP_PASSWORD_FILE'
DEFAULT_PASSWORD_FILE: Final = '/run/secrets/op_smtp/password'  # nosec B105  a path, not a secret

Security = Literal['starttls', 'tls', 'none']
DEFAULT_PORTS: Final[dict[str, int]] = {'starttls': 587, 'tls': 465, 'none': 25}
MailOff = Literal['not_set', 'password_file']
"""Why email is off: no mail server is set, or the user name's password file cannot be read."""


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
    def from_section(cls, email: EmailSettings) -> SmtpSettings | None:
        """The account of the saved ``email`` section, or ``None`` while no host is set."""
        if email.host is None or email.sender is None:
            return None
        return cls(
            host=email.host,
            port=email.port or DEFAULT_PORTS[email.security],
            security=email.security,
            username=email.username,
            sender=email.sender,
            password_file=Path(env_str(PASSWORD_FILE_VAR, DEFAULT_PASSWORD_FILE)),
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


def mail_off_reason(email: EmailSettings) -> MailOff | None:
    """Why email is off for this section, or ``None`` while it is on."""
    account = SmtpSettings.from_section(email)
    if account is None:
        return 'not_set'
    try:
        account.password()
    except EnvError:
        return 'password_file'
    return None


def smtp_account(email: EmailSettings) -> SmtpSettings | None:
    """The account to send through, or ``None`` while email is off (see :func:`mail_off_reason`)."""
    return None if mail_off_reason(email) is not None else SmtpSettings.from_section(email)
