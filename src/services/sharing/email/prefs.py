"""A person's email choices and the unsubscribe token every email carries (chapter 15 INTERFACE section 11).

Every kind is on until the person turns it off. The token of an email is ``HMAC-SHA256(key, "<person>:<kind>")``
(``hmac``, https://docs.python.org/3/library/hmac.html), URL-safe base64, 43 characters: the same token for the
same person and kind in every email, so an old email's link keeps working. The key is derived from the database
application password the process already holds, never stored; only the token's SHA-256 is stored
(``notification_prefs.unsubscribe_hash``), as a visitor token is, so the database holds no usable token. A
token can only switch one kind of mail off. The token sits in a URL path, which an access log keeps.

An unknown token is not an error to the caller of the one-click ``POST``: it answers as a known one does.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from typing import TYPE_CHECKING, Final

from src.config.database import DatabaseSettings
from src.db.models.sharing import PREFERENCE_KINDS
from src.db.repos import notifications
from src.domain.share_words import MAIL_OFF_SENTENCES, NOTIFICATION_WORDS, UNSUBSCRIBE_SENTENCE
from src.schemas.curation.sharing_account import (
    NotificationPref,
    NotificationPrefs,
    NotificationPrefsPut,
    UnsubscribeView,
)
from src.services.accounts.credentials import credential_tx, person_tx
from src.services.accounts.sessions import token_digest
from src.services.sharing.email.outbox import email_off_reason


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

MAX_TOKEN: Final = 128
_LABEL: Final = b'op-unsubscribe-v1:'
_WORDS = {w.kind: w for w in NOTIFICATION_WORDS}


def _key() -> bytes:
    password = DatabaseSettings.from_env().app_password_file.read_text(encoding='utf-8').strip()
    return hmac.digest(password.encode(), _LABEL, hashlib.sha256)


def token_for(user_key: int, kind: str) -> str:
    """The unsubscribe token of this person and kind."""
    mac = hmac.digest(_key(), f'{user_key}:{kind}'.encode(), hashlib.sha256)
    return base64.urlsafe_b64encode(mac).rstrip(b'=').decode()


async def _view(session: AsyncSession, on: dict[str, bool]) -> NotificationPrefs:
    """The kinds with the person's choice, and whether email is set up (a mail account and a public address), with
    the served reason while it is not."""
    off = await email_off_reason(session)
    return NotificationPrefs(
        prefs=[
            NotificationPref(kind=w.kind, label=w.label, help=w.help, email=on.get(w.kind, True))
            for w in NOTIFICATION_WORDS
        ],
        mail_configured=off is None,
        sentence=None if off is None else MAIL_OFF_SENTENCES[off],
    )


async def read(user_key: int) -> NotificationPrefs:
    """``GET {U}/notifications``: every kind with the person's choice."""
    async with person_tx(user_key, 'notification preferences') as session:
        return await _view(session, await notifications.preferences_of(session, user_key))


async def change(user_key: int, body: NotificationPrefsPut) -> NotificationPrefs:
    """``PUT {U}/notifications``: set the kinds named; a kind not named stays as it is."""
    async with person_tx(user_key, 'notification preferences') as session:
        for item in body.changes:
            await notifications.set_preference(
                session,
                user_key,
                item.kind,
                item.email,
                token_digest(token_for(user_key, item.kind)),
            )
        return await _view(session, await notifications.preferences_of(session, user_key))


async def view_of(token: str) -> UnsubscribeView | None:
    """``GET .../unsubscribe/{token}``: what the confirmation page asks, or ``None`` for an unknown token."""
    if not 0 < len(token) <= MAX_TOKEN:
        return None
    async with credential_tx('unsubscribe view') as session:
        kind = await notifications.kind_by_hash(session, token_digest(token))
    if kind is None or kind not in PREFERENCE_KINDS:
        return None
    words = _WORDS[kind]
    return UnsubscribeView(
        kind=words.kind,
        label=words.label,
        sentence=UNSUBSCRIBE_SENTENCE.format(what=words.label),
    )


async def unsubscribe(token: str) -> None:
    """``POST .../unsubscribe/{token}``: switch off the kind the token belongs to. An unknown token does nothing,
    and the caller cannot tell."""
    if not 0 < len(token) <= MAX_TOKEN:
        return
    async with credential_tx('unsubscribe') as session:
        await notifications.switch_off_by_hash(session, token_digest(token))
