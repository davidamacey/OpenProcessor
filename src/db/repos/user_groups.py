"""A person's groups of accounts and their members (chapter 15 INTERFACE section 4, statement S19).

Every function takes the caller's session inside the caller's own transaction and never commits. They run under
the person's own actor: the policies of ``schema_0038/security.py`` show a person the groups they own, the
members of those groups and their own memberships, and let only a group's owner write its members. Each
statement still names the owner it means, so the plan uses ``ix_user_groups_owner`` and the policy is a second
fence, not the only one.

* S19 a person's groups (``ix_user_groups_owner``), the people of a set of groups in one statement (the primary
  key of ``user_group_members``) and the groups a person belongs to (``ix_user_group_members_user``).

The database holds two limits a check cannot count: the 200 people of a group (a trigger that locks the group
row first) and one group name per person, case-insensitively (``uq_user_groups_name``). Both are translated
here into the two errors a service answers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.exc import DBAPIError

from src.db.models.sharing import UserGroup, UserGroupMember


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

_CHECK_VIOLATION = '23514'
_UNIQUE_VIOLATION = '23505'
_GROUP_FULL = 'group_full'
_NAME_KEY = 'uq_user_groups_name'


class GroupFullError(Exception):
    """The trigger of ``user_group_members`` refused a person past the limit of a group."""


class GroupNameTakenError(Exception):
    """The owner already has a group of that name (``uq_user_groups_name``)."""


class GroupRecord(NamedTuple):
    group_key: int
    group_id: uuid.UUID
    name: str
    created_at: dt.datetime


_COLUMNS = (UserGroup.group_key, UserGroup.group_id, UserGroup.name, UserGroup.created_at)


def _detail(exc: DBAPIError) -> tuple[str | None, str, str]:
    """The SQLSTATE, the first line of the message and the constraint of a database error."""
    orig = exc.orig
    diag = getattr(orig, 'diag', None)
    message = getattr(diag, 'message_primary', None) or str(orig)
    constraint = getattr(diag, 'constraint_name', None) or ''
    return getattr(orig, 'sqlstate', None), message, constraint


def owned_groups_stmt(owner_user_key: int) -> Select[*tuple[Any, ...]]:
    return (
        select(*_COLUMNS)
        .where(UserGroup.owner_user_key == owner_user_key)
        .order_by(func.lower(UserGroup.name), UserGroup.group_key)
    )


async def groups_owned_by(session: AsyncSession, owner_user_key: int) -> list[GroupRecord]:
    """S19: the groups a person made, by name (``ix_user_groups_owner``; at most ``MAX_GROUPS_PER_PERSON``)."""
    rows = (await session.execute(owned_groups_stmt(owner_user_key))).all()
    return [GroupRecord(*row) for row in rows]


async def count_owned(session: AsyncSession, owner_user_key: int) -> int:
    """S19: how many groups a person made (``ix_user_groups_owner``)."""
    stmt = select(func.count()).where(UserGroup.owner_user_key == owner_user_key)
    return int((await session.execute(stmt)).scalar_one())


async def owned_group(
    session: AsyncSession, owner_user_key: int, group_id: uuid.UUID, *, lock: bool = False
) -> GroupRecord | None:
    """S19: the group with this wire id when the person owns it (``uq_user_groups_group_id``, then the owner
    is compared); ``lock`` takes the row ``FOR UPDATE`` so two writers of one group go one after the other."""
    stmt = select(*_COLUMNS).where(
        UserGroup.group_id == group_id, UserGroup.owner_user_key == owner_user_key
    )
    if lock:
        stmt = stmt.with_for_update()
    row = (await session.execute(stmt)).one_or_none()
    return None if row is None else GroupRecord(*row)


async def insert_group(session: AsyncSession, owner_user_key: int, name: str) -> GroupRecord:
    """A new group; ``GroupNameTakenError`` when the person has one of that name."""
    stmt = insert(UserGroup).values(owner_user_key=owner_user_key, name=name).returning(*_COLUMNS)
    try:
        row = (await session.execute(stmt)).one()
    except DBAPIError as exc:
        _raise_name_taken(exc)
        raise
    return GroupRecord(*row)


async def rename_group(session: AsyncSession, group_key: int, name: str) -> None:
    """Rename a group; ``GroupNameTakenError`` when the owner has another of that name."""
    try:
        await session.execute(
            update(UserGroup).where(UserGroup.group_key == group_key).values(name=name)
        )
    except DBAPIError as exc:
        _raise_name_taken(exc)
        raise


def _raise_name_taken(exc: DBAPIError) -> None:
    state, _message, constraint = _detail(exc)
    if state == _UNIQUE_VIOLATION and constraint == _NAME_KEY:
        raise GroupNameTakenError from exc


async def delete_group(session: AsyncSession, group_key: int) -> None:
    """Delete a group; its members and every grant that names it go with it (the foreign keys cascade)."""
    await session.execute(delete(UserGroup).where(UserGroup.group_key == group_key))


def members_of_groups_stmt(group_keys: Collection[int]) -> Select[*tuple[Any, ...]]:
    return select(UserGroupMember.group_key, UserGroupMember.user_key).where(
        UserGroupMember.group_key.in_(list(group_keys))
    )


async def members_of_groups(
    session: AsyncSession, group_keys: Collection[int]
) -> dict[int, list[int]]:
    """S19: the people of each group, in one statement (the primary key of ``user_group_members``)."""
    found: dict[int, list[int]] = {key: [] for key in group_keys}
    if not found:
        return found
    for group_key, user_key in (await session.execute(members_of_groups_stmt(found))).all():
        found[group_key].append(user_key)
    return found


def groups_of_stmt(user_key: int) -> Select[*tuple[Any, ...]]:
    return select(UserGroupMember.group_key).where(UserGroupMember.user_key == user_key)


async def groups_of(session: AsyncSession, user_key: int) -> list[int]:
    """S19: the keys of the groups the person belongs to, whoever owns them (``ix_user_group_members_user``)."""
    return sorted((await session.execute(groups_of_stmt(user_key))).scalars())


async def add_members(session: AsyncSession, group_key: int, user_keys: Collection[int]) -> None:
    """Put people into a group; ``GroupFullError`` when it would hold more than the limit (the trigger counts
    after it locked the group, so two writers cannot both pass)."""
    if not user_keys:
        return
    try:
        await session.execute(
            insert(UserGroupMember),
            [{'group_key': group_key, 'user_key': key} for key in sorted(user_keys)],
        )
    except DBAPIError as exc:
        state, message, _constraint = _detail(exc)
        if state == _CHECK_VIOLATION and message.startswith(_GROUP_FULL):
            raise GroupFullError from exc
        raise


async def remove_members(session: AsyncSession, group_key: int, user_keys: Collection[int]) -> None:
    """Take people out of a group."""
    if not user_keys:
        return
    await session.execute(
        delete(UserGroupMember).where(
            UserGroupMember.group_key == group_key, UserGroupMember.user_key.in_(list(user_keys))
        )
    )
