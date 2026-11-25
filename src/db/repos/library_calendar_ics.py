"""The statements of the ICS calendar accounts: made once (a file or a link), one calendar each.

Every function takes a session inside ``project_tx`` and never commits. An ICS account holds exactly one
calendar (its source, ``external_id`` ``ics``), switched on from the start: there is nothing for a person to
pick. A link's sealed address is the account's secret; a file account has none. The accounts of a project
are a handful, read by the project prefix of ``uq_calendar_accounts_account_id``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import func, insert, select, update

from src.db.models.library_advanced import CalendarAccount, CalendarSource
from src.db.repos.library_calendar import AccountRow, get_account


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

SOURCE_EXTERNAL_ID = 'ics'
PROVIDERS = ('ics_file', 'ics_url')


async def count_accounts(session: AsyncSession, project: uuid.UUID) -> int:
    """How many ICS accounts the project holds (file and link)."""
    return int(
        (
            await session.execute(
                select(func.count())
                .select_from(CalendarAccount)
                .where(
                    CalendarAccount.project_id == project, CalendarAccount.provider.in_(PROVIDERS)
                )
            )
        ).scalar_one()
    )


async def create_account(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    provider: str,
    display_name: str,
    ciphertext: bytes | None,
    key_id: str | None,
    title: str,
    time_zone: str,
) -> tuple[AccountRow, int]:
    """A new ICS account with its one calendar; ``(account, source_key)``."""
    key, account_id = (
        await session.execute(
            insert(CalendarAccount)
            .values(
                project_id=project,
                provider=provider,
                display_name=display_name,
                status='active',
                secret_ciphertext=ciphertext,
                secret_key_id=key_id,
                scopes=[],
            )
            .returning(CalendarAccount.account_key, CalendarAccount.account_id)
        )
    ).one()
    source_key = (
        await session.execute(
            insert(CalendarSource)
            .values(
                project_id=project,
                account_key=key,
                external_id=SOURCE_EXTERNAL_ID,
                title=title,
                time_zone=time_zone,
                enabled=True,
            )
            .returning(CalendarSource.source_key)
        )
    ).scalar_one()
    saved = await get_account(session, project, account_id)
    if saved is None:
        raise RuntimeError('the account just made is not readable')
    return saved, int(source_key)


async def retitle_source(
    session: AsyncSession, project: uuid.UUID, source_key: int, title: str, time_zone: str
) -> None:
    """The calendar's own title and zone, as the file says them, by the primary key."""
    await session.execute(
        update(CalendarSource)
        .where(CalendarSource.project_id == project, CalendarSource.source_key == source_key)
        .values(title=title, time_zone=time_zone)
    )
