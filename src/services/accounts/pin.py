"""The locked folder's PIN and the elevation it opens (chapter 13, INTERFACE section 10).

The PIN is six digits, hashed with Argon2id exactly as a password is (one hasher, one limiter of concurrent
hashes: :mod:`src.services.accounts.passwords`; the hash is a gate, not encryption: the files of locked photos
are stored as any original). Three limits count only wrong tries: 5 in 15 minutes per person (``pin_person``,
429 ``too_many_attempts``), and a cumulative count of 15 since the last right PIN or the last step-up
(``pin_cumulative``), after which the PIN refuses until the person confirms their password or passkey again
(NIST SP 800-63B-4 section 3.2.2 asks for a hard limit on consecutive failures; six digits are 10^6 values).
A step-up that is still fresh when the folder next refuses on the cumulative count clears it: a step-up needs
the password, and the 5-in-15 limit holds at most five more tries inside its 10-minute window.

Unlocking sets ``elevated_at`` and ``elevated_until`` on the session; locking, a PIN change, a password change
(:func:`src.services.accounts.account.change_password`) and sign-out end it. A key never has an elevation.
Every function takes the signed-in session's record and runs as the person (``credentials.person_tx``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.db.repos import account_pin, accounts
from src.domain import locked_elevation
from src.services.accounts import AccountRefusalError, audit, passwords, rate_limits, sessions
from src.services.accounts.credentials import person_tx


if TYPE_CHECKING:
    import datetime as dt

    from src.domain.account_records import SessionRecord

logger = logging.getLogger(__name__)


class PinNeedsSignInError(Exception):
    """Fifteen wrong PINs in a row: the PIN refuses until the person confirms their sign-in again (403
    ``pin_wrong`` with its own sentence)."""


@dataclass(frozen=True, slots=True)
class Elevation:
    """The folder's state after an unlock or a lock."""

    elevated_until: dt.datetime | None
    seconds_left: int


def _acted(context: audit.AuditContext, record: SessionRecord) -> audit.AuditContext:
    return audit.AuditContext(
        ip=context.ip,
        user_agent=context.user_agent,
        actor_user_key=record.user_key,
        session_id=record.id,
    )


async def set_pin(record: SessionRecord, pin: str, context: audit.AuditContext) -> int:
    """Set or reset the PIN (the route asks for a step-up first); every session's folder shuts, the locked
    photos stay locked. Answers how many sessions had it open."""
    hashed = await passwords.hash_password(pin)
    now = sessions.utc_now()
    key = str(record.user_key)
    async with person_tx(record.user_key, 'pin set') as session:
        await account_pin.set_pin_hash(session, record.user_key, hashed, now)
        closed = await account_pin.end_user_elevation(session, record.user_key)
        await audit.record_in(
            session,
            'pin_set',
            'ok',
            _acted(context, record),
            subject_user_key=record.user_key,
            detail={'sessions_closed': closed},
        )
    await rate_limits.clear('pin_person', key)
    await rate_limits.clear('pin_cumulative', key)
    return closed


async def has_pin(user_key: int) -> bool:
    """Whether the person has set a PIN."""
    async with person_tx(user_key, 'pin exists') as session:
        user = await accounts.user_by_key(session, user_key)
    return user is not None and user.pin_hash is not None


async def _gate_cumulative(record: SessionRecord, key: str, context: audit.AuditContext) -> None:
    """Refuse at fifteen wrong tries unless the person confirmed their sign-in recently."""
    try:
        await rate_limits.ensure_room('pin_cumulative', key, context=context)
    except AccountRefusalError as exc:
        if exc.code != 'too_many_attempts':
            raise
        if not sessions.reauth_fresh(record, sessions.utc_now()):
            raise PinNeedsSignInError from None
        await rate_limits.clear('pin_cumulative', key)


async def unlock(record: SessionRecord, pin: str, context: audit.AuditContext) -> Elevation:
    """Open the folder for 15 minutes on this session with the right PIN.

    Raises:
        AccountRefusalError: 409 ``pin_not_set``; 403 ``pin_wrong``; 429 ``too_many_attempts`` (5 wrong
            tries in 15 minutes); 503 when the limiter cannot be reached.
        PinNeedsSignInError: fifteen wrong tries since the last right one.
    """
    key = str(record.user_key)
    await rate_limits.ensure_room('pin_person', key, context=context)
    async with person_tx(record.user_key, 'pin read') as session:
        user = await accounts.user_by_key(session, record.user_key)
    if user is None or user.state != 'active':
        raise AccountRefusalError(401, 'session_expired', clear_cookie=True)
    if user.pin_hash is None:
        raise AccountRefusalError(409, 'pin_not_set')
    await _gate_cumulative(record, key, context)
    ok, rehash = await passwords.verify_password(user.pin_hash, pin)
    acted = _acted(context, record)
    if not ok:
        await rate_limits.record_failure('pin_person', key)
        await rate_limits.record_failure('pin_cumulative', key)
        await audit.record('pin_failed', 'refused', acted, subject_user_key=record.user_key)
        raise AccountRefusalError(403, 'pin_wrong')
    now = sessions.utc_now()
    at, until = locked_elevation.opened(now)
    async with person_tx(record.user_key, 'locked unlock') as session:
        await account_pin.open_elevation(session, record.session_key, at, until)
        if rehash is not None:
            await account_pin.set_pin_hash(session, record.user_key, rehash, now)
        await audit.record_in(
            session, 'locked_unlocked', 'ok', acted, subject_user_key=record.user_key
        )
    await rate_limits.clear('pin_person', key)
    await rate_limits.clear('pin_cumulative', key)
    return Elevation(until, locked_elevation.seconds_left(until, now))


async def lock(record: SessionRecord) -> Elevation:
    """Shut the folder on this session now."""
    async with person_tx(record.user_key, 'locked lock') as session:
        await accounts.end_elevation(session, record.session_key)
    return Elevation(None, 0)


async def extend(record: SessionRecord, now: dt.datetime) -> dt.datetime | None:
    """A read inside the folder moves the end of the elevation (to 15 minutes after the read, at most 60
    after the unlock); answers the end after the read. Best effort: a failed write leaves the earlier end,
    never an error on the read."""
    new = locked_elevation.extended_until(record.elevated_at, record.elevated_until, now)
    if new is None or record.elevated_until is None:
        return record.elevated_until
    try:
        async with person_tx(record.user_key, 'locked extend') as session:
            moved = await account_pin.extend_elevation(
                session, record.session_key, read_until=record.elevated_until, until=new
            )
    except (SQLAlchemyError, OSError) as exc:
        logger.warning('locked_extend_failed error=%s', type(exc).__name__)
        return record.elevated_until
    return new if moved else record.elevated_until
