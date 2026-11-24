"""Calendar accounts and their sources: the statements of sign-in, the list and the disconnect.

Every function takes a session inside ``project_tx`` and never commits. An account is addressed from
outside by its ``account_id`` (a uuid) and inside by ``account_key``. The accounts of a project are a
handful, read by the project prefix of ``uq_calendar_accounts_account_id (project_id, account_id)``;
the sources of an account by ``uq_calendar_sources_account_external (account_key, external_id)``. The
secret column is written here and read only by :func:`secret_of`, so a list never loads it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.library_advanced import (
    CalendarAccount,
    CalendarEvent,
    CalendarMatch,
    CalendarSource,
)


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.calendar_remote import RemoteCalendar


@dataclass(frozen=True)
class AccountRow:
    """An account without its secret."""

    account_key: int
    account_id: uuid.UUID
    provider: str
    display_name: str
    status: str
    last_sync_at: dt.datetime | None
    last_error: str | None
    sources_enabled: int


_ENABLED = (
    select(func.count())
    .where(
        CalendarSource.account_key == CalendarAccount.account_key,
        CalendarSource.enabled,
    )
    .correlate(CalendarAccount)
    .scalar_subquery()
)
_ROW = (
    CalendarAccount.account_key,
    CalendarAccount.account_id,
    CalendarAccount.provider,
    CalendarAccount.display_name,
    CalendarAccount.status,
    CalendarAccount.last_sync_at,
    CalendarAccount.last_error,
    _ENABLED.label('sources_enabled'),
)


def _row(values: Sequence[object]) -> AccountRow:
    return AccountRow(*values)  # type: ignore[arg-type]


async def list_accounts(session: AsyncSession, project: uuid.UUID) -> list[AccountRow]:
    """Every account of the project, oldest first (a handful: no paging)."""
    rows = await session.execute(
        select(*_ROW)
        .where(CalendarAccount.project_id == project)
        .order_by(CalendarAccount.account_key)
    )
    return [_row(r) for r in rows]


async def get_account(
    session: AsyncSession, project: uuid.UUID, account_id: uuid.UUID
) -> AccountRow | None:
    found = (
        await session.execute(
            select(*_ROW).where(
                CalendarAccount.project_id == project, CalendarAccount.account_id == account_id
            )
        )
    ).first()
    return None if found is None else _row(found)


async def secret_of(
    session: AsyncSession, project: uuid.UUID, account_key: int
) -> tuple[bytes | None, str | None]:
    """``(ciphertext, key_id)`` of an account: the one read of the sealed secret."""
    found = (
        await session.execute(
            select(CalendarAccount.secret_ciphertext, CalendarAccount.secret_key_id).where(
                CalendarAccount.project_id == project, CalendarAccount.account_key == account_key
            )
        )
    ).first()
    return (None, None) if found is None else (found[0], found[1])


async def upsert_google_account(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    display_name: str,
    ciphertext: bytes,
    key_id: str,
    scopes: Sequence[str],
) -> AccountRow:
    """The project's Google account of this address with the sealed secret, made if it is new and
    replaced if it exists, in one statement on ``uq_calendar_accounts_google_identity``: two sign-ins at
    once make one row. An account that was disconnected (``disabled``) is active again with its calendars
    and entries."""
    insert = pg_insert(CalendarAccount).values(
        project_id=project,
        provider='google',
        display_name=display_name,
        status='active',
        secret_ciphertext=ciphertext,
        secret_key_id=key_id,
        scopes=list(scopes),
    )
    key = (
        await session.execute(
            insert.on_conflict_do_update(
                index_elements=['project_id', 'display_name'],
                index_where=text("provider = 'google'"),
                set_={
                    'secret_ciphertext': insert.excluded.secret_ciphertext,
                    'secret_key_id': insert.excluded.secret_key_id,
                    'scopes': insert.excluded.scopes,
                    'status': 'active',
                    'last_error': None,
                },
            ).returning(CalendarAccount.account_key)
        )
    ).scalar_one()
    saved = (await session.execute(select(*_ROW).where(CalendarAccount.account_key == key))).first()
    assert saved is not None
    return _row(saved)


async def replace_secret(
    session: AsyncSession,
    project: uuid.UUID,
    account_key: int,
    *,
    ciphertext: bytes,
    key_id: str,
    scopes: Sequence[str],
) -> None:
    """A reconnect: the new sealed secret replaces the old, the account is active again and keeps its
    sources, events and sync tokens."""
    await session.execute(
        update(CalendarAccount)
        .where(CalendarAccount.project_id == project, CalendarAccount.account_key == account_key)
        .values(
            secret_ciphertext=ciphertext,
            secret_key_id=key_id,
            scopes=list(scopes),
            status='active',
            last_error=None,
        )
    )


async def upsert_sources(
    session: AsyncSession,
    project: uuid.UUID,
    account_key: int,
    calendars: Sequence[RemoteCalendar],
) -> None:
    """The account's calendars by ``uq_calendar_sources_account_external``. A new one starts switched
    off (the person picks); a known one keeps its switch and sync state and takes the new title and
    time zone."""
    if not calendars:
        return
    insert = pg_insert(CalendarSource).values(
        [
            {
                'project_id': project,
                'account_key': account_key,
                'external_id': c.external_id,
                'title': c.title,
                'time_zone': c.time_zone,
                'enabled': False,
            }
            for c in calendars
        ]
    )
    await session.execute(
        insert.on_conflict_do_update(
            index_elements=['account_key', 'external_id'],
            set_={'title': insert.excluded.title, 'time_zone': insert.excluded.time_zone},
        )
    )


@dataclass(frozen=True)
class Counts:
    """What an account holds that a disconnect may delete."""

    events: int
    matches: int


def counts_statement(project: uuid.UUID, account_key: int) -> Select[Any]:
    """The one statement :func:`counts_of` sends (the plan test reads its plan)."""
    sources = select(CalendarSource.source_key).where(
        CalendarSource.project_id == project, CalendarSource.account_key == account_key
    )
    events = (
        select(func.count())
        .select_from(CalendarEvent)
        .where(CalendarEvent.source_key.in_(sources))
        .scalar_subquery()
    )
    matches = (
        select(func.count())
        .select_from(CalendarMatch)
        .join(CalendarEvent, CalendarEvent.calendar_event_key == CalendarMatch.calendar_event_key)
        .where(CalendarEvent.source_key.in_(sources))
        .scalar_subquery()
    )
    return select(events, matches)


async def counts_of(session: AsyncSession, project: uuid.UUID, account_key: int) -> Counts:
    """The entries and matches under an account: the entries by ``uq_calendar_events_source_external``
    (it leads with ``source_key``), the matches by ``uq_calendar_matches_pair`` (it leads with the
    entry), the sources by ``uq_calendar_sources_account_external``."""
    found = (await session.execute(counts_statement(project, account_key))).one()
    return Counts(events=found[0], matches=found[1])


async def drop_secret(session: AsyncSession, project: uuid.UUID, account_key: int) -> None:
    """A disconnect that keeps the events: the sealed secret and the granted scopes are deleted, the
    account is ``disabled`` and its calendars forget their sync tokens (a reconnect starts with a full
    sync). The stored entries stay as a frozen snapshot."""
    await session.execute(
        update(CalendarAccount)
        .where(CalendarAccount.project_id == project, CalendarAccount.account_key == account_key)
        .values(
            secret_ciphertext=None,
            secret_key_id=None,
            scopes=[],
            status='disabled',
            last_error=None,
        )
    )
    await session.execute(
        update(CalendarSource)
        .where(CalendarSource.project_id == project, CalendarSource.account_key == account_key)
        .values(sync_token=None)
    )


async def delete_account(session: AsyncSession, project: uuid.UUID, account_key: int) -> None:
    """The account and, through the cascading foreign keys, its calendars, entries and matches."""
    await session.execute(
        delete(CalendarAccount).where(
            CalendarAccount.project_id == project, CalendarAccount.account_key == account_key
        )
    )
