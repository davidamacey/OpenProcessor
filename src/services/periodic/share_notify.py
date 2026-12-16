"""``op.periodic.share_notify``: send the due emails of sharing (chapter 15 INTERFACE sections 4 and 9).

Every minute, under the advisory lock ``SHARE_NOTIFY``, at most :data:`~src.domain.share_words.TICK_BATCH` due rows
of the outbox (S18). A row is sent only while its person is active (a setup or reset link also to a person still
waiting to set up) with an address, the kind is still on, and the server's account and an ``https``
``OP_PUBLIC_URL`` are set; otherwise it ends unsent with a code (``kind_off``, ``not_active``, ``no_address``) or,
when the account is not set, waits. The photos added to one album are one email: the rows of one person and album
that are due are merged, and the count is taken now, in one set statement under the library's share rule
(``where_media``): a photo or video that is hidden, kept out or unprocessed is not counted, and none left means
no email.

Each send is outside any database transaction (the SMTP call blocks, so it runs in a thread); each row is marked
in its own transaction after the server accepted it. A failure keeps the row with ``attempts + 1`` and a later
``send_after`` (1, 5, 30, 120 minutes), and after six attempts the row is final; a permanent answer (a 5yz reply,
RFC 5321 section 4.2.1) makes it final at once. Retries are the outbox's own: the
tick is idempotent, and a crash between the server's acceptance and the mark sends that one email again
(at-least-once).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.accounts import account_settings
from src.config.advisory_locks import SHARE_NOTIFY
from src.config.project_context import bind_project
from src.config.smtp import SmtpSettings, smtp_settings
from src.core.logging import get_logger
from src.db.repos import notifications
from src.db.session import async_session_factory, deployment_tx, project_tx, system_actor
from src.domain.share_words import (
    ENDED_EXPIRED,
    ENDED_GONE,
    ENDED_KIND_OFF,
    ENDED_NO_ADDRESS,
    ENDED_NOT_ACTIVE,
    ENDED_NOTHING_SHARED,
    EXPIRE_AFTER,
    MAX_ATTEMPTS,
    RETRY_DELAYS,
    SEND_SETTINGS,
    TICK_BATCH,
    TICK_BUDGET_SECONDS,
)
from src.domain.wire_ids import parse_dashed
from src.services.accounts import sessions
from src.services.library.memories.eligibility import shared_eligibility
from src.services.periodic.runner import read_tick_projects, tick_lock
from src.services.sharing.email import compose, prefs, send
from src.services.sharing.email.outbox import photos_added_prefix


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord
    from src.db.repos.notifications import DueRow

logger = get_logger(__name__)

SETUP_STATES = frozenset({'pending', 'active'})
SHARED_PATH = '/shared/albums/'
PARTNER_PATH = '/shared/partners/'
UNSUBSCRIBE_PATH = '/notifications/unsubscribe/'
UNSUBSCRIBE_PAGE_PATH = '/unsubscribe/'


@dataclass
class NotifyReport:
    sent: int = 0
    ended: int = 0
    failed: int = 0
    waiting: int = 0
    skipped_busy: bool = False
    disabled: bool = False
    refused: str | None = None
    codes: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Unit:
    """What one email is for: one row, or the rows of one person's digest of one album."""

    rows: tuple[DueRow, ...]

    @property
    def head(self) -> DueRow:
        return self.rows[0]


def _units(rows: list[DueRow]) -> list[Unit]:
    """The rows of one person and album's ``photos_added`` are one unit; every other row is its own."""
    units: list[Unit] = []
    digests: dict[tuple[int, str], list[DueRow]] = defaultdict(list)
    for row in rows:
        if row.kind == 'photos_added':
            digests[(row.user_key, str(row.payload.get('share_id')))].append(row)
        else:
            units.append(Unit((row,)))
    units.extend(Unit(tuple(group)) for group in digests.values())
    return sorted(units, key=lambda u: u.head.outbox_key)


def retry_at(now: dt.datetime, attempts_before: int) -> dt.datetime | None:
    """When a row that has failed ``attempts_before + 1`` times is tried again; ``None``: it is final."""
    failures = attempts_before + 1
    if failures >= MAX_ATTEMPTS:
        return None
    return now + RETRY_DELAYS[min(failures - 1, len(RETRY_DELAYS) - 1)]


def _uuid(value: Any) -> uuid.UUID | None:
    return parse_dashed(str(value))


@dataclass
class Facts:
    """What the emails of one tick name, read once for the whole batch."""

    names: dict[uuid.UUID, str]
    shares: dict[uuid.UUID, notifications.ShareFact]
    off: set[tuple[int, str]]


async def _facts(rows: list[DueRow]) -> Facts:
    people, shares = set[uuid.UUID](), set[uuid.UUID]()
    for row in rows:
        for name in ('by', 'author', 'owner'):
            if (found := _uuid(row.payload.get(name))) is not None:
                people.add(found)
        if (share := _uuid(row.payload.get('share_id'))) is not None:
            shares.add(share)
    async with _tx() as session:
        return Facts(
            names=await notifications.display_names(session, people),
            shares=await notifications.share_facts(session, shares),
            off=await notifications.preferences_off(session, {r.user_key for r in rows}),
        )


@asynccontextmanager
async def _tx() -> AsyncIterator[AsyncSession]:
    """A session in a deployment-wide transaction as the system; commits on a clean exit."""
    async with async_session_factory()() as session:
        with system_actor('share notify'):
            async with deployment_tx(session, 'share notify'):
                yield session


def _skip_code(unit: Unit, facts: Facts, now: dt.datetime) -> str | None:
    """Why a unit ends unsent, or ``None`` when it is to be sent."""
    row = unit.head
    if now - min(r.created_at for r in unit.rows) > EXPIRE_AFTER:
        return ENDED_EXPIRED
    states = SETUP_STATES if row.kind == 'account_link' else {'active'}
    if row.state not in states:
        return ENDED_NOT_ACTIVE
    if not row.email:
        return ENDED_NO_ADDRESS
    if row.kind != 'account_link' and (row.user_key, row.kind) in facts.off:
        return ENDED_KIND_OFF
    return None


async def _count(unit: Unit, facts: Facts, records: dict[uuid.UUID, ProjectRecord]) -> int | None:
    """The photos and videos of a digest that are in the album now and shared; ``None`` when the share is gone."""
    share = facts.shares.get(_uuid(unit.head.payload.get('share_id')) or uuid.UUID(int=0))
    record = None if share is None else records.get(share.project_id)
    if share is None or record is None:
        return None
    ids = list(
        dict.fromkeys(
            found
            for row in unit.rows
            for item in row.payload.get('photo_ids', [])
            if (found := _uuid(item)) is not None
        )
    )
    with bind_project(record), system_actor('share notify count'):
        async with async_session_factory()() as session:
            rule = await shared_eligibility(session, share.project_id)
            async with project_tx(session, share.project_id):
                return await notifications.count_shared(
                    session,
                    project_id=share.project_id,
                    album_entity_key=share.album_entity_key,
                    image_ids=ids,
                    where_shared=rule.where_media,
                    params=rule.params,
                )


def _mail(unit: Unit, facts: Facts, public: str, count: int | None) -> compose.Mail | None:
    row = unit.head
    payload = row.payload
    address, name = row.email or '', row.display_name
    if row.kind == 'account_link':
        url = payload.get('url')
        if not isinstance(url, str) or not url:
            return None
        return compose.Mail(
            kind=row.kind,
            link=url,
            reset=bool(payload.get('reset')),
            to_address=address,
            to_name=name,
        )
    unsubscribe, unsubscribe_page = unsubscribe_links(
        public, prefs.token_for(row.user_key, row.kind)
    )
    share = facts.shares.get(_uuid(payload.get('share_id')) or uuid.UUID(int=0))
    who = (
        facts.names.get(found)
        if (found := _uuid(payload.get('by') or payload.get('author') or payload.get('owner')))
        else None
    )
    if row.kind == 'partner_added':
        partner = _uuid(payload.get('partner_id'))
        if partner is None:
            return None
        link = f'{public}{PARTNER_PATH}{partner}'
        return compose.Mail(
            kind=row.kind,
            link=link,
            sharer=who,
            unsubscribe_url=unsubscribe,
            unsubscribe_page_url=unsubscribe_page,
            to_address=address,
            to_name=name,
        )
    if share is None:
        return None
    link = f'{public}{SHARED_PATH}{share.share_id}'
    return compose.Mail(
        kind=row.kind,
        link=link,
        sharer=who,
        album=share.title,
        count=count,
        unsubscribe_url=unsubscribe,
        unsubscribe_page_url=unsubscribe_page,
        to_address=address,
        to_name=name,
    )


def unsubscribe_links(public: str, token: str) -> tuple[str, str]:
    """The API address a mail client POSTs to and the Cropwright page a person opens, for one token."""
    return (
        f'{public}{_api_prefix()}{UNSUBSCRIBE_PATH}{token}',
        f'{public}{UNSUBSCRIBE_PAGE_PATH}{token}',
    )


def _api_prefix() -> str:
    from src.config.curation_accessors import base_curation_config

    return str(base_curation_config().api_prefix)


async def _finish(unit: Unit, now: dt.datetime, code: str | None) -> None:
    async with _tx() as session:
        await notifications.finish(session, [r.outbox_key for r in unit.rows], now, code=code)


async def _failed(unit: Unit, code: str, now: dt.datetime, *, permanent: bool = False) -> None:
    """Keep each row for a later try, or end it when the server's answer was permanent (RFC 5321 section 4.2.1)."""
    async with _tx() as session:
        for row in unit.rows:
            later = None if permanent else retry_at(now, row.attempts)
            await notifications.fail(session, row.outbox_key, code=code, retry_at=later, now=now)


async def _prepare(unit: Unit) -> None:
    """The token the email carries is the one the person's preference row holds the hash of."""
    head = unit.head
    if head.kind == 'account_link':
        return
    async with _tx() as session:
        await notifications.remember_token(
            session,
            head.user_key,
            head.kind,
            sessions.token_digest(prefs.token_for(head.user_key, head.kind)),
        )


async def tick(
    *,
    now: dt.datetime | None = None,
    connector: Callable[[SmtpSettings], Any] = send.connect,
) -> NotifyReport:
    """One minute's sending. ``connector`` opens the SMTP connection (a test passes a fake)."""
    moment = now or dt.datetime.now(dt.UTC)
    report = NotifyReport()
    settings = smtp_settings()
    public = account_settings().public_origin
    if settings is None or public is None or not public.startswith('https://'):
        report.disabled = True
        return report
    async with tick_lock(SHARE_NOTIFY) as held:
        if not held:
            report.skipped_busy = True
            return report
        try:
            await send.require_private_host(settings)
        except send.SendError as exc:
            report.refused = exc.code
            logger.warning('share_notify_refused', code=exc.code)
            return report
        async with _tx() as session:
            rows = await notifications.due_rows(session, moment, TICK_BATCH)
            more = await _digest_siblings(session, moment, rows)
        units = _units([*rows, *more])
        if not units:
            return report
        facts = await _facts([*rows, *more])
        records = {r.id: r.record for r in await asyncio.to_thread(read_tick_projects)}
        started = time.monotonic()
        with send.Mailer(settings, connector=connector) as mailer:
            for unit in units:
                if time.monotonic() - started > TICK_BUDGET_SECONDS:
                    report.waiting += 1
                    continue
                await _one(unit, facts, records, public, mailer, moment, report)
    logger.info(
        'share_notify',
        sent=report.sent,
        ended=report.ended,
        failed=report.failed,
        waiting=report.waiting,
    )
    return report


async def _digest_siblings(session: Any, now: dt.datetime, rows: list[DueRow]) -> list[DueRow]:
    """The due rows of a digest that the batch's limit cut off, so one email holds them all."""
    seen = {r.outbox_key for r in rows}
    more: list[DueRow] = []
    groups = {
        (r.user_key, str(r.payload.get('share_id'))) for r in rows if r.kind == 'photos_added'
    }
    if len(rows) < TICK_BATCH:
        return more
    for user_key, share in groups:
        found = await notifications.due_group(
            session,
            now,
            user_key=user_key,
            kind='photos_added',
            key_prefix=photos_added_prefix(share, user_key),
        )
        more.extend(r for r in found if r.outbox_key not in seen)
    return more


async def _one(
    unit: Unit,
    facts: Facts,
    records: dict[uuid.UUID, ProjectRecord],
    public: str,
    mailer: send.Mailer,
    now: dt.datetime,
    report: NotifyReport,
) -> None:
    def ended(code: str) -> None:
        report.ended += 1
        report.codes[code] = report.codes.get(code, 0) + 1

    code = _skip_code(unit, facts, now)
    if code is not None:
        await _finish(unit, now, code)
        ended(code)
        return
    count: int | None = None
    if unit.head.kind == 'photos_added':
        count = await _count(unit, facts, records)
        if count is None:
            await _finish(unit, now, ENDED_GONE)
            ended(ENDED_GONE)
            return
        if count == 0:
            await _finish(unit, now, ENDED_NOTHING_SHARED)
            ended(ENDED_NOTHING_SHARED)
            return
    mail = _mail(unit, facts, public, count)
    if mail is None:
        await _finish(unit, now, ENDED_GONE)
        ended(ENDED_GONE)
        return
    try:
        message = compose.build_message(mail, sender=_sender())
        await _prepare(unit)
        await asyncio.to_thread(mailer.send, message)
    except (send.SendError, compose.ComposeError) as exc:
        failure = exc.code if isinstance(exc, send.SendError) else SEND_SETTINGS
        await _failed(
            unit, failure, now, permanent=isinstance(exc, send.SendError) and exc.permanent
        )
        report.failed += 1
        return
    await _finish(unit, now, None)
    report.sent += 1


def _sender() -> str:
    settings = smtp_settings()
    if settings is None:  # pragma: no cover  tick() has already checked
        raise send.SendError(SEND_SETTINGS)
    return settings.sender
