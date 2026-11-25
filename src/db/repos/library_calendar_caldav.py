"""The statements of the CalDAV calendar accounts: made by a connection, found again by the server and user.

Every function takes a session inside ``project_tx`` and never commits. A CalDAV account has no one calendar
(its sources are the calendars of the server, listed at the connection and switched on by the person), and its
secret is the sealed server address, user name and password. ``provider_subject`` is ``<host>|<user name>``,
which is what makes a second connection with the same server and user a reconnect of the same account (a new
password replaces the old). The accounts of a project are a handful, read by the project prefix of
``uq_calendar_accounts_account_id``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import func, insert, select

from src.db.models.library_advanced import CalendarAccount
from src.db.repos.library_calendar import AccountRow, get_account


if TYPE_CHECKING:
    import uuid

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

PROVIDER = 'caldav'


def count_statement(project: uuid.UUID) -> Select[Any]:
    """The one statement :func:`count_accounts` sends (the plan test reads its plan): the project's accounts by
    the project prefix of ``uq_calendar_accounts_account_id``, filtered by provider."""
    return (
        select(func.count())
        .select_from(CalendarAccount)
        .where(CalendarAccount.project_id == project, CalendarAccount.provider == PROVIDER)
    )


def find_statement(project: uuid.UUID, subject: str) -> Select[Any]:
    """The one statement :func:`find_by_subject` sends: the same prefix of ``uq_calendar_accounts_account_id``,
    filtered by provider and subject (a project holds a handful of accounts)."""
    return (
        select(CalendarAccount.account_id)
        .where(
            CalendarAccount.project_id == project,
            CalendarAccount.provider == PROVIDER,
            CalendarAccount.provider_subject == subject,
        )
        .order_by(CalendarAccount.account_key)
        .limit(1)
    )


async def count_accounts(session: AsyncSession, project: uuid.UUID) -> int:
    """How many CalDAV accounts the project holds."""
    return int((await session.execute(count_statement(project))).scalar_one())


async def find_by_subject(
    session: AsyncSession, project: uuid.UUID, subject: str
) -> AccountRow | None:
    """The project's CalDAV account for this server and user, or ``None``."""
    found = (await session.execute(find_statement(project, subject))).scalar_one_or_none()
    return None if found is None else await get_account(session, project, found)


async def create_account(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    subject: str,
    display_name: str,
    ciphertext: bytes,
    key_id: str,
) -> AccountRow:
    """A new active CalDAV account with its sealed connection."""
    account_id = (
        await session.execute(
            insert(CalendarAccount)
            .values(
                project_id=project,
                provider=PROVIDER,
                provider_subject=subject,
                display_name=display_name,
                status='active',
                secret_ciphertext=ciphertext,
                secret_key_id=key_id,
                scopes=[],
            )
            .returning(CalendarAccount.account_id)
        )
    ).scalar_one()
    saved = await get_account(session, project, account_id)
    if saved is None:
        raise RuntimeError('the account just made is not readable')
    return saved
