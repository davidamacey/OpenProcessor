"""Partner shares: the libraries a person shares whole with one other person (chapter 15 INTERFACE section 4,
statement S14).

Every function takes the caller's session inside the caller's transaction and never commits. The two sides read
under different bindings:

* The library's owner reads and writes a library's partner shares inside ``project_tx`` of their own library
  (``partners_of_library``, ``partner_of_library``, the writes). The statements lead with ``project_id``, so they
  read ``uq_partner_shares_library`` (and ``uq_partner_shares_partner_id`` for one share by its wire id).
* A partner's own shares span libraries, so they are read in a deployment transaction of the service that owns
  the lookup (``partners_of_person``: ``ix_partner_shares_partner``), one keyset page at a time.

Names of the people come from the people directory, never from a join here: another person's row is not
visible to a person's own actor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.projects import Project
from src.db.models.sharing import PartnerShare
from src.db.repos.share_directory import PartnerRecord


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession


class LibraryPartner(NamedTuple):
    """A partner share as the library's owner sees it."""

    partner_key: int
    partner_id: uuid.UUID
    partner_user_key: int
    details: str
    allow_download: bool
    created_at: dt.datetime
    include_plate_text: bool


_LIBRARY_COLUMNS = (
    PartnerShare.partner_key,
    PartnerShare.partner_id,
    PartnerShare.partner_user_key,
    PartnerShare.details,
    PartnerShare.allow_download,
    PartnerShare.created_at,
    PartnerShare.include_plate_text,
)


def partners_of_library_stmt(project_id: uuid.UUID, limit: int) -> Select[*tuple[Any, ...]]:
    return (
        select(*_LIBRARY_COLUMNS)
        .where(PartnerShare.project_id == project_id)
        .order_by(PartnerShare.partner_key)
        .limit(limit)
    )


async def partners_of_library(
    session: AsyncSession, project_id: uuid.UUID, limit: int
) -> list[LibraryPartner]:
    """S14: the library's partner shares, oldest first, at most ``limit`` (``uq_partner_shares_library``)."""
    rows = (await session.execute(partners_of_library_stmt(project_id, limit))).all()
    return [LibraryPartner(*row) for row in rows]


def partner_of_library_stmt(
    project_id: uuid.UUID, partner_id: uuid.UUID
) -> Select[*tuple[Any, ...]]:
    return select(*_LIBRARY_COLUMNS).where(
        PartnerShare.partner_id == partner_id, PartnerShare.project_id == project_id
    )


async def partner_of_library(
    session: AsyncSession, project_id: uuid.UUID, partner_id: uuid.UUID
) -> LibraryPartner | None:
    """S14: one of the library's partner shares by its wire id (``uq_partner_shares_partner_id``); a share of
    another library is not found."""
    row = (await session.execute(partner_of_library_stmt(project_id, partner_id))).one_or_none()
    return None if row is None else LibraryPartner(*row)


async def count_of_library(session: AsyncSession, project_id: uuid.UUID) -> int:
    """S14: how many partners the library has (``uq_partner_shares_library``)."""
    stmt = select(func.count()).where(PartnerShare.project_id == project_id)
    return int((await session.execute(stmt)).scalar_one())


async def insert_partner(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    owner_user_key: int,
    partner_user_key: int,
    details: str,
    allow_download: bool,
    include_plate_text: bool,
) -> LibraryPartner | None:
    """A new partner share; ``None`` when the library already has one for this person (one per partner)."""
    stmt = (
        pg_insert(PartnerShare)
        .values(
            project_id=project_id,
            owner_user_key=owner_user_key,
            partner_user_key=partner_user_key,
            details=details,
            allow_download=allow_download,
            include_plate_text=include_plate_text,
        )
        .on_conflict_do_nothing(index_elements=['project_id', 'partner_user_key'])
        .returning(*_LIBRARY_COLUMNS)
    )
    row = (await session.execute(stmt)).one_or_none()
    return None if row is None else LibraryPartner(*row)


async def update_partner(
    session: AsyncSession,
    partner_key: int,
    *,
    details: str,
    allow_download: bool,
    include_plate_text: bool,
) -> None:
    """Set the choices of a partner share (by primary key)."""
    await session.execute(
        update(PartnerShare)
        .where(PartnerShare.partner_key == partner_key)
        .values(
            details=details, allow_download=allow_download, include_plate_text=include_plate_text
        )
    )


async def delete_partner(session: AsyncSession, partner_key: int) -> None:
    """End a partner share: the partner's next request is the one 404 (``op_bind_scope`` finds no row)."""
    await session.execute(delete(PartnerShare).where(PartnerShare.partner_key == partner_key))


def partners_of_person_stmt(
    user_key: int, *, after: int | None, limit: int
) -> Select[*tuple[Any, ...]]:
    """The libraries shared whole with a person, newest first, with each library's slug (a request binds a
    library by its slug); keyset on the share key."""
    stmt = (
        select(
            PartnerShare.partner_key,
            PartnerShare.partner_id,
            PartnerShare.project_id,
            Project.slug.label('project_slug'),
            PartnerShare.owner_user_key,
            PartnerShare.partner_user_key,
            PartnerShare.details,
            PartnerShare.allow_download,
            PartnerShare.include_plate_text,
        )
        .join(Project, Project.id == PartnerShare.project_id)
        .where(PartnerShare.partner_user_key == user_key)
        .order_by(PartnerShare.partner_key.desc())
        .limit(limit)
    )
    return stmt if after is None else stmt.where(PartnerShare.partner_key < after)


async def partners_of_person(
    session: AsyncSession, user_key: int, *, after: int | None, limit: int
) -> list[PartnerRecord]:
    """S14: the partner shares a person holds, newest first, at most ``limit`` after the share key ``after``
    (``ix_partner_shares_partner``). Whether each is live now is the database's ``op_bind_scope`` at the bind."""
    rows = (
        await session.execute(partners_of_person_stmt(user_key, after=after, limit=limit))
    ).all()
    return [PartnerRecord._make(row) for row in rows]
