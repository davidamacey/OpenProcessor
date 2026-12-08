"""The sender: Python's ``smtplib`` to the owner's own mail account (chapter 15 D14).

``starttls`` (``SMTP`` then ``starttls(context=ssl.create_default_context())``) or ``tls`` (``SMTP_SSL``); ``none``
only to a host on this network, judged by :func:`~src.services.labeling.vlm_url_policy.acompute_locality` before
every connection. A timeout of :data:`~src.domain.share_words.SMTP_TIMEOUT_SECONDS` is on every call. The calls
block, so a tick runs them in a thread (``asyncio.to_thread``); nothing here runs in a request handler, and no
database transaction is open while one runs.

Docs: https://docs.python.org/3/library/smtplib.html (``SMTP``, ``SMTP_SSL``, ``starttls``, ``send_message``),
https://docs.python.org/3/library/ssl.html#ssl.create_default_context.

A password, a message body or an address never reaches a log: a failure keeps a code only.
"""

from __future__ import annotations

import smtplib
import ssl
from typing import TYPE_CHECKING, Any, Final

from src.domain.share_words import (
    SEND_ADDRESS,
    SEND_LOCALITY,
    SEND_REFUSED,
    SEND_SETTINGS,
    SEND_UNREACHABLE,
    SMTP_TIMEOUT_SECONDS,
)
from src.services.labeling.vlm_url_policy import acompute_locality


if TYPE_CHECKING:
    from collections.abc import Callable
    from email.message import EmailMessage
    from types import TracebackType

    from src.config.smtp import SmtpSettings

PRIVATE_LOCALITIES = frozenset({'compose', 'host', 'private'})
"""Where an unencrypted connection is allowed: this host, this compose network, this local network."""


PERMANENT_FROM: Final = 500
"""RFC 5321 section 4.2.1: a 4yz reply is transient (the sender tries again later), a 5yz reply is permanent (it
does not)."""


class SendError(Exception):
    """A message the server did not accept. ``code`` is what the outbox keeps (no message text); ``permanent`` is
    set when the server's answer was a 5yz one, which a later try cannot change."""

    def __init__(self, code: str, *, permanent: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.permanent = permanent


async def require_private_host(settings: SmtpSettings) -> None:
    """Refuse ``none`` security to a host that is not on this network (the name is resolved now).

    Raises:
        SendError: ``smtp_not_private``.
    """
    if settings.security != 'none':
        return
    if await acompute_locality(f'http://{settings.host}') not in PRIVATE_LOCALITIES:
        raise SendError(SEND_LOCALITY)


def connect(settings: SmtpSettings) -> smtplib.SMTP:
    """One logged-in connection to the account's server."""
    context = ssl.create_default_context()
    if settings.security == 'tls':
        smtp: smtplib.SMTP = smtplib.SMTP_SSL(
            settings.host, settings.port, timeout=SMTP_TIMEOUT_SECONDS, context=context
        )
    else:
        smtp = smtplib.SMTP(settings.host, settings.port, timeout=SMTP_TIMEOUT_SECONDS)
        if settings.security == 'starttls':
            smtp.starttls(context=context)
    password = settings.password()
    if settings.username is not None and password is not None:
        smtp.login(settings.username, password)
    return smtp


class Mailer:
    """One connection for the messages of one tick, opened on the first and closed at the end.

    ``connect`` is the function that opens it; a test passes one that returns a fake ``smtplib.SMTP``.
    """

    def __init__(
        self,
        settings: SmtpSettings,
        *,
        connector: Callable[[SmtpSettings], Any] = connect,
    ) -> None:
        self._settings = settings
        self._connector = connector
        self._smtp: Any = None

    def __enter__(self) -> Mailer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        smtp, self._smtp = self._smtp, None
        if smtp is None:
            return
        try:
            smtp.quit()
        except (smtplib.SMTPException, OSError):
            smtp.close()

    def send(self, message: EmailMessage) -> None:
        """Hand one message to the server; returns once the server accepted it.

        Raises:
            SendError: with the code of what went wrong; the connection is dropped so the next send opens a new one.
        """
        try:
            if self._smtp is None:
                self._smtp = self._connector(self._settings)
            self._smtp.send_message(message)
        except smtplib.SMTPRecipientsRefused as exc:
            permanent = all(code >= PERMANENT_FROM for code, _ in exc.recipients.values())
            raise SendError(SEND_ADDRESS, permanent=permanent) from None
        except smtplib.SMTPAuthenticationError:
            self._drop()  # the account's password is the owner's to fix: the mail waits for it
            raise SendError(SEND_REFUSED) from None
        except smtplib.SMTPResponseException as exc:
            self._drop()
            raise SendError(SEND_REFUSED, permanent=exc.smtp_code >= PERMANENT_FROM) from None
        except (smtplib.SMTPException, OSError, ssl.SSLError):
            self._drop()
            raise SendError(SEND_UNREACHABLE) from None
        except ValueError:
            raise SendError(SEND_SETTINGS) from None

    def _drop(self) -> None:
        smtp, self._smtp = self._smtp, None
        if smtp is not None:
            smtp.close()
