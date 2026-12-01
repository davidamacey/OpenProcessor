"""The source folders an admin granted to each person (``user_source_roots``, chapter 13).

Every function takes the caller's session inside the caller's own transaction and never commits. A person
reads their own rows under their own actor; an admin's reads and writes of other people's rows run under
the system actor (the table's policy, ``schema_0036/security.py``). Statement A17 is the person's roots
by the primary key's leading column.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.accounts import User, UserSourceRoot


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from sqlalchemy.ext.asyncio import AsyncSession


async def granted_names(session: AsyncSession, user_key: int) -> frozenset[str]:
    """A17: the root names granted to the person (``pk_user_source_roots``, leading ``user_key``)."""
    stmt = select(UserSourceRoot.root_name).where(UserSourceRoot.user_key == user_key)
    return frozenset((await session.execute(stmt)).scalars())


async def grant_counts(session: AsyncSession) -> dict[str, int]:
    """Per root name, how many people hold it. The table holds at most one row per person and
    configured root, and only the admin route reads it."""
    stmt = select(UserSourceRoot.root_name, func.count()).group_by(UserSourceRoot.root_name)
    return {name: int(count) for name, count in (await session.execute(stmt)).all()}


async def user_key_of(session: AsyncSession, user_id: uuid.UUID) -> int | None:
    """The key of the person with this public id (``users.id`` is unique), or ``None``."""
    stmt = select(User.user_key).where(User.id == user_id)
    return (await session.execute(stmt)).scalar_one_or_none()


async def replace_grants(
    session: AsyncSession, user_key: int, names: Collection[str], granted_by: int | None
) -> tuple[list[str], list[str]]:
    """Make the person's grants exactly ``names``. Answers ``(added, removed)``, each sorted."""
    wanted = set(names)
    before = await granted_names(session, user_key)
    removed = sorted(before - wanted)
    added = sorted(wanted - before)
    if removed:
        await session.execute(
            delete(UserSourceRoot).where(
                UserSourceRoot.user_key == user_key, UserSourceRoot.root_name.in_(removed)
            )
        )
    if added:
        await session.execute(
            pg_insert(UserSourceRoot)
            .values(
                [
                    {'user_key': user_key, 'root_name': name, 'granted_by_user_key': granted_by}
                    for name in added
                ]
            )
            .on_conflict_do_nothing()
        )
    return added, removed
