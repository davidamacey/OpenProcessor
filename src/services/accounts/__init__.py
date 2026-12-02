"""Accounts: passwords, sessions, setup links, rate limits and the audit writer (chapter 13).

The package holds one type of its own: :class:`AccountRefusalError`, what a service raises when the
person's request must be refused with a stable code. The app answers it through
``src.core.auth.install_account_error_handlers`` (status, the ``ConfigErrorDetail`` body with the
served sentence of ``src.domain.account_words``, ``Retry-After`` and a cleared cookie when asked).
Services stay free of HTTP types.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from src.schemas.curation.config_common import ErrorCode


class AccountRefusalError(Exception):
    """A refusal with a status and one of the codes of ``ACCOUNT_REFUSALS``.

    ``retry_after`` is seconds for a ``Retry-After`` header; ``clear_cookie`` asks the answer to
    delete the session cookie (an expired or revoked session).
    """

    def __init__(
        self,
        status: int,
        code: ErrorCode,
        *,
        retry_after: int | None = None,
        clear_cookie: bool = False,
    ) -> None:
        super().__init__(f'{status} {code}')
        self.status = status
        self.code = code
        self.retry_after = retry_after
        self.clear_cookie = clear_cookie
