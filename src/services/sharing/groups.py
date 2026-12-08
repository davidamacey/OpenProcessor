"""A person's groups of accounts ("Family"): make one, rename it, set who is in it, delete it (chapter 15
INTERFACE sections 4 and 11).

The groups and their members are rows of the person's own: every write runs under the person's actor, so the
database's policies (``schema_0038/security.py``) refuse another owner's group even if a statement named it,
and a group that is not the caller's is the same "not found" as one that is not there. A person is added by
public id and only if active; a person already in the group stays when they are sent again, whatever their
state, so an owner can save a list that holds someone since disabled. At most ``MAX_GROUP_MEMBERS`` people:
the database's trigger counts (two writers of one group go one after the other) and this module turns its
refusal into ``group_full``. Sharing an album with a group is the album's lane; a group's members are read
at each request by the grant rule (``op_share_role``), so a person added later sees the album at the next
request and a group deleted takes its grants with it.

The names and hints of the people come from :mod:`src.services.sharing.directory`, which reads other people's
rows as the system; a group's own rows are never read under that actor.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import user_groups as repo
from src.db.session import async_session_factory, bind_user_actor, deployment_tx
from src.domain.share_words import MAX_GROUPS_PER_PERSON
from src.domain.wire_ids import parse_dashed_set
from src.services.sharing import directory


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import AsyncIterator, Collection, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class GroupRequestError(Exception):
    """A request about groups that cannot be met. ``code`` is one of ``share_words.GROUP_REFUSAL_WORDS``; the
    route turns it into a status and a served sentence."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class GroupView:
    group_id: uuid.UUID
    name: str
    created_at: dt.datetime
    members: list[directory.Pick]


@asynccontextmanager
async def _person_tx(user_key: int) -> AsyncIterator[AsyncSession]:
    """A transaction under the person's own actor: the user tables' policies show them their own rows."""
    with bind_user_actor(user_key):
        async with async_session_factory()() as session, deployment_tx(session, 'own groups'):
            yield session


def _public_ids(raw: Collection[str]) -> set[uuid.UUID]:
    found = parse_dashed_set(raw)
    if found is None:
        raise GroupRequestError('unknown_member')
    return found


def _view(
    group: repo.GroupRecord, keys: Collection[int], picks: dict[int, directory.Pick]
) -> GroupView:
    people = sorted(
        (picks[key] for key in keys if key in picks),
        key=lambda pick: (pick.display_name.casefold(), pick.user_key),
    )
    return GroupView(group.group_id, group.name, group.created_at, people)


async def list_groups(user_key: int) -> list[GroupView]:
    """The groups the person made, by name, each with its people."""
    async with _person_tx(user_key) as session:
        groups = await repo.groups_owned_by(session, user_key)
        members = await repo.members_of_groups(session, [g.group_key for g in groups])
    picks = await directory.picks_of({key for keys in members.values() for key in keys})
    return [_view(g, members[g.group_key], picks) for g in groups]


async def create_group(user_key: int, name: str, member_ids: Sequence[str]) -> GroupView:
    """A new group of this name holding these people; ``unknown_member`` for a public id that is no active
    person, ``group_name_taken`` and ``too_many_groups`` as the words say."""
    wanted = _public_ids(member_ids)
    active = await directory.active_keys(wanted)
    if wanted - active.keys():
        raise GroupRequestError('unknown_member')
    keys = set(active.values())
    async with _person_tx(user_key) as session:
        if await repo.count_owned(session, user_key) >= MAX_GROUPS_PER_PERSON:
            raise GroupRequestError('too_many_groups')
        try:
            group = await repo.insert_group(session, user_key, name.strip())
            await repo.add_members(session, group.group_key, keys)
        except repo.GroupNameTakenError:
            raise GroupRequestError('group_name_taken') from None
        except repo.GroupFullError:
            raise GroupRequestError('group_full') from None
    return _view(group, keys, await directory.picks_of(keys))


async def rename_group(user_key: int, group_id: uuid.UUID, name: str) -> GroupView:
    """Rename a group of the person's; ``group_not_found`` for any other."""
    async with _person_tx(user_key) as session:
        group = await repo.owned_group(session, user_key, group_id, lock=True)
        if group is None:
            raise GroupRequestError('group_not_found')
        try:
            await repo.rename_group(session, group.group_key, name.strip())
        except repo.GroupNameTakenError:
            raise GroupRequestError('group_name_taken') from None
        keys = (await repo.members_of_groups(session, [group.group_key]))[group.group_key]
    renamed = group._replace(name=name.strip())
    return _view(renamed, keys, await directory.picks_of(keys))


async def delete_group(user_key: int, group_id: uuid.UUID) -> None:
    """Delete a group of the person's with its people and every album grant that names it."""
    async with _person_tx(user_key) as session:
        group = await repo.owned_group(session, user_key, group_id, lock=True)
        if group is None:
            raise GroupRequestError('group_not_found')
        await repo.delete_group(session, group.group_key)


async def _current_members(user_key: int, group_id: uuid.UUID) -> list[int]:
    async with _person_tx(user_key) as session:
        group = await repo.owned_group(session, user_key, group_id)
        if group is None:
            raise GroupRequestError('group_not_found')
        return (await repo.members_of_groups(session, [group.group_key]))[group.group_key]


async def _member_keys(user_key: int, group_id: uuid.UUID, wanted: set[uuid.UUID]) -> set[int]:
    """The keys of the people ``wanted`` names: those already in the group whatever their state, and the active
    people among the rest; ``unknown_member`` for any other id."""
    present = await directory.picks_of(await _current_members(user_key, group_id))
    already = {pick.user_id: key for key, pick in present.items()}
    fresh = wanted - already.keys()
    new = await directory.active_keys(fresh)
    if fresh - new.keys():
        raise GroupRequestError('unknown_member')
    return {already[i] for i in wanted & already.keys()} | set(new.values())


async def set_members(user_key: int, group_id: uuid.UUID, member_ids: Sequence[str]) -> GroupView:
    """Make the group's people exactly these. A person already in it stays whatever their state; a new one
    must be an active person (``unknown_member``); more than the limit is ``group_full``."""
    keys = await _member_keys(user_key, group_id, _public_ids(member_ids))
    async with _person_tx(user_key) as session:
        group = await repo.owned_group(session, user_key, group_id, lock=True)
        if group is None:
            raise GroupRequestError('group_not_found')
        before = set((await repo.members_of_groups(session, [group.group_key]))[group.group_key])
        await repo.remove_members(session, group.group_key, before - keys)
        try:
            await repo.add_members(session, group.group_key, keys - before)
        except repo.GroupFullError:
            raise GroupRequestError('group_full') from None
    return _view(group, keys, await directory.picks_of(keys))


async def groups_of(session: AsyncSession, user_key: int) -> list[int]:
    """The keys of the groups the person belongs to, for a lane that grants or reads through a group (the
    grant rule itself is the database's ``op_share_role``; a role is never worked out from this list)."""
    return await repo.groups_of(session, user_key)
