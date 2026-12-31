"""The visitor's side of public links: open, the password, the guest name and the link page (chapter 15
INTERFACE section 7, items 3, 4 and 6).

A visitor holds no account. They open a link with its key (from the address fragment) or its custom address;
every answer to "is there such a link?" is one 404, the same body and headers for a key nobody made, a link
that was revoked and a revoked link that also expired (a revoke is checked first); only a key that matched an
expired, not revoked link answers 410, so a stranger who guesses a key learns nothing, and the owner's
revoke is the end. Opening makes a visitor session (``gate`` while a password is still to be given, else
``open``) and the cookie of that link.

The password is checked by chapter 13's hasher (``passwords.verify_password``: Argon2id, run in a worker
thread under the one process-wide ``HASH_CONCURRENCY`` limiter and answered 503 ``sign_in_busy`` when it
is full) behind chapter 13's limiter (``limits`` moving window on Valkey, shared by every API process): per
address ``30/minute``, wrong passwords per (link, address) ``10/15 minutes`` and per link ``100/hour``. Room
is tested before the password is checked and a hit is counted only on a failure, so a lock stops even the
right password; one address's failures lock that address only, and the per-link bound is high enough that a
stranger cannot lock a custom-address link for the grandparent it was made for. A limiter that cannot be
reached answers 503 and never lets a password through. The right password replaces the gate session's token
(a token seen before the password is worth nothing after it).
"""

from __future__ import annotations

import datetime as dt
import secrets
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.db.repos import share_links, share_uploads
from src.db.repos.project_members import owner_key_of
from src.db.repos.share_directory import LinkSessionRecord
from src.domain.date_words import day_words
from src.domain.share_words import LINK_VIEW_SENTENCE, LINK_VIEW_SENTENCE_ANON
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.sharing import LinkGate
from src.schemas.curation.sharing_reads import LinkView
from src.services.accounts import AccountRefusalError, audit, passwords, rate_limits, sessions
from src.services.sharing import credentials, link_sessions, views
from src.services.sharing.refusals import expired, not_found


if TYPE_CHECKING:
    from src.db.repos.share_directory import LinkRecord
    from src.schemas.curation.sharing import LinkOpen
    from src.services.sharing.guard import ShareScope

LinkVisit = LinkSessionRecord
"""The visitor's session with its link, as ``authenticate`` read it (a router holds it by this name)."""

ADDRESS_LIMIT: Final = 'share_address'
PASSWORD_WRONG_LIMIT: Final = 'share_password_wrong'
PASSWORD_LINK_LIMIT: Final = 'share_password_link'
MIN_RETRY_AFTER: Final = 1


class LinkLockedError(Exception):
    """Too many wrong passwords for this link from this address (or for the link): the route answers 429
    ``share_password_locked`` with ``Retry-After``."""

    def __init__(self, retry_after: int) -> None:
        super().__init__(f'locked for {retry_after} s')
        self.retry_after = retry_after


class WrongPasswordError(Exception):
    """The password is not the link's."""


@dataclass(frozen=True, slots=True)
class Visit:
    """What opening or the password answered: the gate for the page and the token for the cookie (``None`` when
    the visit already held an open session and no new token was made)."""

    link_id: uuid.UUID
    gate: LinkGate
    token: str | None
    expires_at: dt.datetime | None


def _gate(link: LinkRecord, title: str | None, *, needs_password: bool) -> LinkGate:
    return LinkGate(
        link_id=str(link.link_id),
        needs_password=needs_password,
        title=None if needs_password else title,
    )


def _live(link: LinkRecord, now: dt.datetime) -> None:
    """The refusals of a link that was found by its key: revoked first (also when expired), then expired."""
    if link.revoked_at is not None:
        raise not_found('revoked')
    if link.expires_at <= now:
        raise expired()


async def _opened(link: LinkRecord, context: audit.AuditContext) -> None:
    await audit.record(
        'share_link_opened',
        'ok',
        context,
        project_id=link.project_id,
        detail={'link_id': str(link.link_id)},
    )
    await credentials.touch_link(link.link_key)


async def open_link(body: LinkOpen, *, address: str, context: audit.AuditContext) -> Visit:
    """``POST {V}/open``: the link of a key or a custom address, and a visitor session for it.

    Raises:
        RequestRejectedError: the one 404 for a key or address nobody made and for a revoked link; 410 for an
            expired one.
        AccountRefusalError: 429 over the address limit, 503 when the limiter cannot be reached.
    """
    await rate_limits.count(ADDRESS_LIMIT, 'open', address, context=context)
    if body.key is not None:
        link = await credentials.link_by_key(body.key)
    else:
        assert body.slug is not None  # LinkOpen's validator: exactly one of the two
        link = await credentials.link_by_slug(body.slug)
    if link is None:
        raise not_found('unknown_link')
    _live(link, sessions.utc_now())
    needs_password = link.password_hash is not None
    issued = await link_sessions.issue(link, needs_password=needs_password)
    if issued is None:
        raise not_found('revoked')
    title = None if needs_password else await credentials.link_title(link.link_key)
    if not needs_password:
        await _opened(link, context)
    return Visit(
        link.link_id,
        _gate(link, title, needs_password=needs_password),
        issued.token,
        issued.expires_at,
    )


async def _check_room(link_id: uuid.UUID, address: str, context: audit.AuditContext) -> None:
    try:
        await rate_limits.ensure_room(PASSWORD_WRONG_LIMIT, str(link_id), address, context=context)
        await rate_limits.ensure_room(PASSWORD_LINK_LIMIT, str(link_id), context=context)
    except AccountRefusalError as exc:
        if exc.code == 'too_many_attempts':
            raise LinkLockedError(exc.retry_after or MIN_RETRY_AFTER) from None
        raise


async def _failed(link: LinkRecord, address: str, context: audit.AuditContext) -> None:
    await rate_limits.record_failure(PASSWORD_WRONG_LIMIT, str(link.link_id), address)
    await rate_limits.record_failure(PASSWORD_LINK_LIMIT, str(link.link_id))
    await audit.record(
        'share_link_password_failed',
        'refused',
        context,
        project_id=link.project_id,
        detail={'link_id': str(link.link_id)},
    )


def _gate_session(found: LinkSessionRecord | None, link_id: str) -> LinkSessionRecord:
    wanted = parse_dashed(link_id)
    if wanted is None:
        raise not_found('malformed_id')
    if found is None or found.link.link_id != wanted:
        raise not_found('no_session')
    return found


async def accept_password(
    link_id: str,
    token: str | None,
    password: str,
    *,
    address: str,
    context: audit.AuditContext,
) -> Visit:
    """``POST {V}/{link_id}/password``: the visitor holding the link's gate session gives the password.

    Raises:
        RequestRejectedError: the one 404 for no cookie, a cookie of another link, a revoked link or an ended
            session; 410 for an expired link.
        LinkLockedError: too many wrong passwords (429 ``share_password_locked``).
        WrongPasswordError: the password is not right.
        AccountRefusalError: 429 over the address limit, 503 when the limiter is unreachable or hashing is busy.
    """
    await rate_limits.count(ADDRESS_LIMIT, 'password', address, context=context)
    found = _gate_session(None if token is None else await link_sessions.read(token), link_id)
    link, now = found.link, sessions.utc_now()
    _live(link, now)
    if found.session_expires_at <= now:
        raise not_found('session_ended')
    if found.state == 'open':
        return Visit(
            link.link_id,
            _gate(link, await credentials.link_title(link.link_key), needs_password=False),
            None,
            None,
        )
    await _check_room(link.link_id, address, context)
    accepted, _rehash = await passwords.verify_password(link.password_hash, password)
    if not accepted:
        await _failed(link, address, context)
        raise WrongPasswordError
    new_token = secrets.token_urlsafe(32)
    expires_at = link_sessions.session_expiry(link.expires_at, now)
    if not await credentials.open_gate_session(
        found.session_key, token_hash=sessions.token_digest(new_token), expires_at=expires_at
    ):
        raise not_found('revoked')
    await rate_limits.clear(PASSWORD_WRONG_LIMIT, str(link.link_id), address)
    await _opened(link, context)
    title = await credentials.link_title(link.link_key)
    return Visit(link.link_id, _gate(link, title, needs_password=False), new_token, expires_at)


async def set_guest_name(found: LinkSessionRecord, name: str) -> LinkGate:
    """``PUT {V}/{link_id}/me``: keep the guest's name on their session."""
    if not await credentials.set_guest_name(found.session_key, name):
        raise not_found('session_gone')
    return _gate(
        found.link, await credentials.link_title(found.link.link_key), needs_password=False
    )


def _until(moment: dt.datetime) -> str:
    return day_words(moment.astimezone(dt.UTC))


async def link_view(scope: ShareScope, found: LinkSessionRecord) -> LinkView:
    """``GET {V}/{link_id}``: what the visitor's page needs to draw itself, every count under the share rule."""
    link = found.link
    allow = scope.allow_upload
    async with views.share_read(scope) as session:
        row = await share_links.link_by_id(session, scope.project_id, link.link_id)
        owner = await owner_key_of(session, scope.project_id)
        counts = (
            await share_uploads.counters(session, scope.project_id, link.link_key)
            if allow
            else None
        )
    if row is None:
        raise not_found('link_gone')
    names = await credentials.display_names([owner]) if owner is not None else {}
    total = await views.shared_count(scope)
    shared_by = names.get(owner) if owner is not None else None
    await credentials.touch_link(link.link_key)
    return LinkView(
        link_id=str(link.link_id),
        title=row.title,
        shared_by=shared_by,
        details=scope.details,
        allow_download=scope.allow_download,
        allow_upload=allow,
        can_zip=scope.allow_download and total.n > 0,
        n_photos=total.n,
        expires_at=link.expires_at.astimezone(dt.UTC).isoformat().replace('+00:00', 'Z'),
        guest_name=found.guest_name,
        upload_files_left=None if counts is None else max(counts.max_files - counts.taken_files, 0),
        upload_bytes_left=None if counts is None else max(counts.max_bytes - counts.taken_bytes, 0),
        sentence=(
            LINK_VIEW_SENTENCE.format(name=shared_by, until=_until(link.expires_at))
            if shared_by
            else LINK_VIEW_SENTENCE_ANON.format(until=_until(link.expires_at))
        ),
    )
