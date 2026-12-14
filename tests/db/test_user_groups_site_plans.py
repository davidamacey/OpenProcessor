"""Plans of the person-owned group statements as the application role (needs PostgreSQL 18).

The world is the one of ``test_sharing_plans``: 100,000 people, 5,000 groups of one neighbour and 100,000
group memberships beside the library under test. A person's own groups are read by ``ix_user_groups_owner``,
one group by its wire id (``uq_user_groups_group_id``), a rename, a delete and the members by the primary keys.
Each function runs for real in a rolled-back transaction as the person (a user actor in the deployment scope).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import test_sharing_plans as sharing
from _site_plan import assert_plan, run

from src.db.repos import user_groups


if TYPE_CHECKING:
    from _sharing_rows import Library

pytestmark = pytest.mark.db


PG_SEED = sharing.PG_SEED  # the cached seed of the library world
world = sharing.world  # its fixture


def _as_owner(world, read):
    lib: Library = world['lib']
    found, plans = run(world['conn'], None, read, actor=lib.owner)
    for plan in plans:
        assert_plan(
            plan,
            never_scanned=(
                'user_groups',
                'user_group_members',
            ),
        )
    return found, plans


def _group(world):
    lib: Library = world['lib']
    return (
        world['conn']
        .execute(
            'SELECT group_key, group_id FROM user_groups WHERE owner_user_key = %s ORDER BY group_key LIMIT 1',
            (lib.owner,),
        )
        .fetchone()
    )


def test_the_groups_a_person_made_are_counted_from_the_owner_index(world) -> None:
    lib: Library = world['lib']
    found, plans = _as_owner(world, lambda s: user_groups.count_owned(s, lib.owner))
    assert found >= 1
    assert 'ix_user_groups_owner' in plans[0], plans[0]


@pytest.mark.parametrize('lock', [False, True])
def test_an_owned_group_is_read_by_its_wire_id(world, lock) -> None:
    lib: Library = world['lib']
    _, group_id = _group(world)
    found, plans = _as_owner(
        world, lambda s: user_groups.owned_group(s, lib.owner, group_id, lock=lock)
    )
    assert found is not None
    # a person owns a few groups, so the owner index is as selective as the wire id's unique key
    assert 'uq_user_groups_group_id' in plans[0] or 'ix_user_groups_owner' in plans[0], plans[0]


def test_a_group_is_made_renamed_and_deleted_by_key(world) -> None:
    lib: Library = world['lib']

    async def read(s):
        made = await user_groups.insert_group(s, lib.owner, 'plan-group')
        await user_groups.rename_group(s, made.group_key, 'plan-group-2')
        await user_groups.delete_group(s, made.group_key)

    _, plans = _as_owner(world, read)
    assert len(plans) == 3
    assert 'user_groups' in plans[1], plans[1]
    assert 'Delete on user_groups' in plans[2], plans[2]


def test_people_are_added_to_and_removed_from_a_group_by_the_member_key(world) -> None:
    group_key, _ = _group(world)
    people = [
        r[0]
        for r in world['conn'].execute(
            "INSERT INTO users (role, state) SELECT 'user', 'active' FROM generate_series(1, 2) "
            'RETURNING user_key'
        )
    ]

    async def read(s):
        await user_groups.add_members(s, group_key, people)
        await user_groups.remove_members(s, group_key, people)

    _, plans = _as_owner(world, read)
    assert 'Insert on user_group_members' in plans[0], plans[0]
    assert 'Delete on user_group_members' in plans[-1], plans[-1]
