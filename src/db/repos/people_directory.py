"""The people directory: what a person may learn of another person's account (chapter 13 fact C13-14, chapter 15).

Only a display name, the public id and the address a hint is cut from; never a state, role, hash or key of
another person. A person's own actor sees no other person's ``users`` row (``schema_0036/security.py``), so
these statements run as the system in ``src.services.sharing.directory``, the one caller, which cuts the
address down before anything leaves the service.

* The people of a set of keys, and the active people of a set of public ids: the primary key and
  ``users.id`` (unique).
* The search by the start of a display name, active people only, by name, one bounded page: the definer function
  ``op_people_by_name`` reads ``ix_users_active_name`` (``text_pattern_ops``, active rows only).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import func, select

from src.db.models.accounts import User


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession


class DirectoryRow(NamedTuple):
    user_key: int
    user_id: uuid.UUID
    display_name: str
    email: str | None


_COLUMNS = (User.user_key, User.id, User.display_name, User.email)


def people_of_stmt(user_keys: Collection[int]) -> Select[*tuple[Any, ...]]:
    return select(*_COLUMNS).where(User.user_key.in_(list(user_keys)), User.state != 'deleted')


async def people_of(session: AsyncSession, user_keys: Collection[int]) -> list[DirectoryRow]:
    """The people of these keys, a person who left (a tombstone) left out."""
    if not user_keys:
        return []
    return [DirectoryRow(*row) for row in (await session.execute(people_of_stmt(user_keys))).all()]


def active_by_public_id_stmt(public_ids: Collection[uuid.UUID]) -> Select[*tuple[Any, ...]]:
    return select(User.id, User.user_key).where(
        User.id.in_(list(public_ids)), User.state == 'active'
    )


async def active_by_public_id(
    session: AsyncSession, public_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, int]:
    """The key of each active person among these public ids (a pending, disabled or deleted person is absent)."""
    if not public_ids:
        return {}
    stmt = active_by_public_id_stmt(public_ids)
    return {row.id: row.user_key for row in (await session.execute(stmt)).all()}


_ESC = '/'


def _pattern(needle: str) -> str:
    return needle.replace(_ESC, _ESC * 2).replace('%', _ESC + '%').replace('_', _ESC + '_') + '%'


def search_active_stmt(needle: str, limit: int) -> Select[*tuple[Any, ...]]:
    # ``op_people_by_name`` (revision 0038) reads ``ix_users_active_name`` past row security, which keeps a
    # ``LIKE`` off the index; the keys join back by equality
    keys = func.op_people_by_name(func.lower(_pattern(needle)), limit).column_valued('found_key')
    return (
        select(*_COLUMNS)
        .where(User.user_key == keys)
        .order_by(func.lower(User.display_name), User.user_key)
    )


async def search_active(session: AsyncSession, needle: str, limit: int) -> list[DirectoryRow]:
    """At most ``limit`` active people whose display name starts with ``needle`` (case-insensitive; ``%`` and
    ``_`` in the needle are literal), by name."""
    stmt = search_active_stmt(needle, limit)
    return [DirectoryRow(*row) for row in (await session.execute(stmt)).all()]
