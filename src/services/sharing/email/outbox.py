"""``enqueue``: one outbox row, written in the caller's transaction (the transactional outbox pattern,
https://microservices.io/patterns/data/transactional-outbox.html).

The writer is any bound scope (an owner sharing an album, a visitor's upload); row security lets it insert a row
for another person and nobody but that person or the system read it back. A writer therefore cannot read the
person's preferences: the tick leaves a kind that is switched off unsent (``kind_off``). Nothing is written while
the server has no mail account (Settings, Server settings, Email) or no public address (``OP_PUBLIC_URL``), so a server that never
set one up holds no rows. A payload holds wire ids and counts only, except an ``account_link`` row, which holds
the setup or reset link until it is sent.

The photos added to one album are rows with one key prefix per person and album (:func:`photos_added_key`), each
naming up to :data:`MAX_PHOTO_IDS` photos (:func:`tell_photos_added`, the one writer: an owner told of a guest's
upload and the people an album is shared with are told through it); every row written inside a window is due at
its end (:func:`digest_due`), and the tick sends one email for them.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import uuid
from typing import TYPE_CHECKING, Any, Final, Literal

from src.config.accounts import account_settings
from src.config.smtp import MailOff, mail_off_reason
from src.db.models.sharing import OUTBOX_KINDS
from src.db.repos import notifications
from src.domain.share_words import DIGEST_WINDOW
from src.domain.wire_ids import parse_dashed, parse_wire
from src.services.server_settings import store


if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_PHOTO_IDS: Final = 2000
"""The most photo ids one ``photos_added`` row names (the most a photos link holds)."""
_ID_KEYS: Final = frozenset({'share_id', 'partner_id', 'by', 'author', 'owner'})


class OutboxError(ValueError):
    """A row that must not be written: an unknown kind, or a payload that holds more than ids and counts."""


type EmailOff = MailOff | Literal['no_public_address']


async def email_off_reason(session: AsyncSession) -> EmailOff | None:
    """Why no row is worth writing, or ``None`` while email is on: the mail account is set (its section of the
    server settings, read on the caller's session) and the server knows its public address."""
    reason = mail_off_reason((await store.read(session)).email)
    if reason is not None:
        return reason
    return None if account_settings().public_origin is not None else 'no_public_address'


async def email_enabled(session: AsyncSession) -> bool:
    """Whether a row is worth writing."""
    return await email_off_reason(session) is None


def photos_added_key(
    share_id: uuid.UUID | str,
    user_key: int,
    window_end: dt.datetime,
    photo_ids: Iterable[uuid.UUID | str],
) -> str:
    """The ``dedupe_key`` of one row of added photos for one person: rows of one album and person share the
    prefix :func:`photos_added_prefix`, and the same photos told in the same window (a repeated event, a resumed
    job's chunk) write no second row. Other photos of the window, or the same ones in a later window, do."""
    named = ','.join(sorted(str(p) for p in photo_ids))
    digest = hashlib.blake2b(named.encode(), digest_size=16).hexdigest()
    return f'{photos_added_prefix(share_id, user_key)}{int(window_end.timestamp())}:{digest}'


def photos_added_prefix(share_id: uuid.UUID | str, user_key: int) -> str:
    return f'photos_added:{share_id}:{user_key}:'


def digest_due(now: dt.datetime) -> dt.datetime:
    """The end of the digest window ``now`` falls in: every row of a window is due at the same moment."""
    seconds = int(DIGEST_WINDOW.total_seconds())
    return dt.datetime.fromtimestamp((int(now.timestamp()) // seconds + 1) * seconds, dt.UTC)


def _dashed(value: object) -> str:
    """A photo's id as the payload keeps it (dashed), from its wire id (32 hex, what a photo's ``image_id`` is
    everywhere it is served) or from the dashed form; any other spelling is refused."""
    text = str(value)
    found = parse_wire(text) or parse_dashed(text)
    if found is None:
        msg = 'photo ids must be wire ids'
        raise OutboxError(msg)
    return str(found)


def _wire_id(name: str, value: object) -> None:
    if parse_dashed(str(value)) is None:
        msg = f'payload {name!r} must be a wire id'
        raise OutboxError(msg)


def _check(kind: str, payload: dict[str, Any]) -> None:
    if kind not in OUTBOX_KINDS:
        msg = f'not a kind of email: {kind!r}'
        raise OutboxError(msg)
    if kind == 'account_link':
        return
    for name, value in payload.items():
        if name in _ID_KEYS:
            _wire_id(name, value)
        elif name == 'photo_ids':
            if not isinstance(value, list) or len(value) > MAX_PHOTO_IDS:
                msg = f'photo_ids is a list of at most {MAX_PHOTO_IDS} wire ids'
                raise OutboxError(msg)
            for item in value:
                _wire_id(name, item)
        elif not isinstance(value, int) or isinstance(value, bool):
            msg = f'payload {name!r} must be a wire id or a count'
            raise OutboxError(msg)


async def enqueue(
    session: AsyncSession,
    user_key: int,
    kind: str,
    payload: dict[str, Any],
    dedupe_key: str,
    send_after: dt.datetime | None = None,
) -> bool:
    """Write one row for the person ``user_key`` in the caller's transaction (a rolled-back caller leaves none).

    Returns ``False`` when nothing was written because email is not set up on this server. A second call with
    the same ``dedupe_key`` writes nothing more (the key is unique across the whole table, so it names the person). ``send_after`` ``None`` is now.

    Raises:
        OutboxError: an unknown kind, or a payload that is not wire ids and counts.
    """
    _check(kind, payload)
    if not await email_enabled(session):
        return False
    await notifications.insert_outbox(
        session,
        user_key=user_key,
        kind=kind,
        payload=payload,
        dedupe_key=dedupe_key,
        send_after=send_after,
    )
    return True


async def tell_photos_added(
    session: AsyncSession,
    share_id: uuid.UUID | str,
    user_keys: Iterable[int],
    image_ids: Iterable[uuid.UUID | str],
    *,
    now: dt.datetime | None = None,
) -> None:
    """Tell each person of ``user_keys`` that these photos were added to the album share ``share_id``: for each
    person, one ``photos_added`` row per :data:`MAX_PHOTO_IDS` photos (every row names its photos, as the tick
    counts them at send time under the share rule), all due at the end of the digest window ``now`` falls in, so
    the tick folds a window's rows into one email. The rows are written by one statement per
    parameter-limit's worth of rows, in the caller's transaction. Nothing is written for no
    person, no photo, or while email is not set up.

    Raises:
        OutboxError: a share id or photo id that is not a wire id (32 hex digits, or the dashed form).
    """
    people = sorted(set(user_keys))
    photos = sorted({_dashed(p) for p in image_ids})
    if not people or not photos or not await email_enabled(session):
        return
    due = digest_due(now or dt.datetime.now(dt.UTC))
    rows: list[notifications.OutboxRow] = []
    for start in range(0, len(photos), MAX_PHOTO_IDS):
        named = photos[start : start + MAX_PHOTO_IDS]
        payload = {'share_id': str(share_id), 'photo_ids': named}
        _check('photos_added', payload)
        rows.extend(
            notifications.OutboxRow(
                person, 'photos_added', payload, photos_added_key(share_id, person, due, named), due
            )
            for person in people
        )
    await notifications.insert_outbox_many(session, rows)
