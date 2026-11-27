"""The calendars of an account: the list, the switches, and "sync now".

A calendar starts switched off when a sign-in lists it; the person picks which to sync. Switching one on
does not start a sync by itself: the 15-minute tick or ``POST .../sync`` does. The entries of a switched-off
calendar stay stored and are left out of every read until it is switched on again.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.db.repos import library_calendar as repo
from src.db.repos.library_calendar import LIMIT_COLUMNS
from src.db.session import project_tx
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_calendar import (
    CalendarSource,
    CalendarSources,
    CalendarSourcesPatch,
)
from src.services.jobs.service import start_job
from src.services.library.calendar.accounts import account_uuid, not_found
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

SYNC_KIND = 'library_calendar_sync'
SYNC_LABEL = 'Calendar sync'


def _wire(row: repo.SourceRow) -> CalendarSource:
    return CalendarSource(
        source_id=str(row.source_id),
        title=row.title,
        enabled=row.enabled,
        time_zone=row.time_zone,
        last_synced_at=None
        if row.full_synced_at is None
        else row.full_synced_at.isoformat().replace('+00:00', 'Z'),
        auto_album_min_photos=row.auto_album_min_photos,
        auto_accept_min_score=row.auto_accept_min_score,
    )


async def _account(session: AsyncSession, project: uuid.UUID, account_id: str) -> repo.AccountRow:
    row = await repo.get_account(session, project, account_uuid(account_id))
    if row is None:
        raise not_found(account_id)
    return row


async def list_sources(
    session: AsyncSession, project: uuid.UUID, account_id: str
) -> CalendarSources:
    """The account's calendars, switched on or off.

    Raises:
        RequestRejectedError: ``404 not_found``.
    """
    async with project_tx(session, project):
        account = await _account(session, project, account_id)
        rows = await repo.sources_of(session, project, account.account_key)
    return CalendarSources(sources=[_wire(r) for r in rows])


async def patch_sources(
    session: AsyncSession, project: uuid.UUID, account_id: str, body: CalendarSourcesPatch
) -> CalendarSources:
    """Switch calendars on or off; every id must be a calendar of this account or nothing changes.

    The two limits (``auto_album_min_photos``, ``auto_accept_min_score``) travel in the same rows: one left out
    is unchanged, an explicit null turns it off.

    Raises:
        RequestRejectedError: ``404 not_found`` for the account or for any calendar id it does not hold.
    """
    wanted: dict[uuid.UUID, tuple[bool, tuple[tuple[str, int | float | None], ...]]] = {}
    for toggle in body.sources:
        limits = tuple(
            sorted((c, getattr(toggle, c)) for c in LIMIT_COLUMNS if c in toggle.model_fields_set)
        )
        try:
            wanted[uuid.UUID(toggle.source_id)] = (toggle.enabled, limits)
        except ValueError:
            raise not_found(toggle.source_id) from None
    async with project_tx(session, project):
        account = await _account(session, project, account_id)
        held = {r.source_id for r in await repo.sources_of(session, project, account.account_key)}
        unknown = sorted(str(i) for i in wanted if i not in held)
        if unknown:
            raise rejection(404, 'not_found', f'no calendar {unknown[0]} in this account')
        groups: dict[tuple[bool, tuple[tuple[str, int | float | None], ...]], list[uuid.UUID]] = {}
        for source_id, change in wanted.items():
            groups.setdefault(change, []).append(source_id)
        for (enabled, limits), ids in groups.items():
            extra = {'limits': dict(limits)} if limits else {}
            await repo.set_enabled(session, project, account.account_key, ids, enabled, **extra)
        rows = await repo.sources_of(session, project, account.account_key)
    return CalendarSources(sources=[_wire(r) for r in rows])


async def start_sync(session: AsyncSession, project: uuid.UUID, account_id: str) -> JobRefWire:
    """Queue a sync of the account now (the job the tick starts too).

    Raises:
        RequestRejectedError: ``404 not_found``; ``409 calendar_needs_reauth`` until the person
            reconnects; ``409 invalid_transition`` for an account that is not a connected Google
            account; ``409 job_busy`` while one of its syncs is queued or running.
    """
    async with project_tx(session, project):
        account = await _account(session, project, account_id)
    if account.provider not in ('google', 'ics_url', 'caldav') or account.status == 'disabled':
        raise rejection(
            409,
            'invalid_transition',
            'only a connected Google, CalDAV or calendar link account can be synced',
        )
    if account.status == 'needs_reauth':
        raise rejection(
            409,
            'calendar_needs_reauth',
            'this connection ended: connect the account again, then sync',
        )
    started = await start_job(
        session,
        SYNC_KIND,
        project,
        params={'account_id': str(account.account_id)},
        requested_by='api',
    )
    return JobRefWire(
        kind=SYNC_KIND, kind_label=SYNC_LABEL, id=str(started.job.id), label=SYNC_LABEL
    )
