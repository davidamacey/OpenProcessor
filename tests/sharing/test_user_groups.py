"""User groups and the people directory (chapter 15, lane L-UG).

The database tier (``-m db``, pending the wave run) drives the services against a real PostgreSQL as the
application role: a group's own rows are the person's (policy), another person's are the same "not found" as
none, the 200-people limit is the trigger's, and the search shows active people by the start of a name only.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _accounts_rows import person
from _people import count, named, public_ids
from _sharing_rows import grant, library

from src.domain.share_words import MAX_GROUPS_PER_PERSON, PEOPLE_FOUND_MAX, VIEWER
from src.schemas.curation.sharing import MAX_GROUP_MEMBERS
from src.services.sharing import credentials, directory, groups
from src.services.sharing.directory import address_hint


# --- the masked address hint: no database -----------------------------------------------------------------


@pytest.mark.parametrize(
    ('email', 'hint'),
    [
        ('dave@example.org', 'd***@example.org'),
        ('D.Macey@mail.example.org', 'D***@mail.example.org'),
        (None, None),
        ('', None),
        ('no-at-sign', None),
        ('@host.test', None),
        ('name@', None),
    ],
)
def test_an_address_is_cut_to_its_first_letter_and_host_or_to_nothing(
    email: str | None, hint: str | None
) -> None:
    assert address_hint(email) == hint


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_makes_a_group_renames_it_and_sees_its_people_by_name(
    super_conn: Any, bound_async_engine: Any
) -> None:
    me = person(super_conn)
    zed = named(super_conn, 'Zed', email='zed@example.org')
    amy = named(super_conn, 'amy')
    made = await groups.create_group(me, ' Family ', public_ids(zed, amy, amy))
    assert made.name == 'Family'
    assert [(p.display_name, p.user_id) for p in made.members] == [('amy', amy[1]), ('Zed', zed[1])]
    assert made.members[1].address_hint == 'z***@example.org'
    renamed = await groups.rename_group(me, made.group_id, 'Close family')
    assert (renamed.name, len(renamed.members)) == ('Close family', 2)
    listed = await groups.list_groups(me)
    assert [(g.group_id, g.name, len(g.members)) for g in listed] == [
        (made.group_id, 'Close family', 2)
    ]
    await groups.delete_group(me, made.group_id)
    assert await groups.list_groups(me) == []
    assert (
        count(
            super_conn,
            'SELECT count(*) FROM user_group_members WHERE group_key IN '
            '(SELECT group_key FROM user_groups WHERE group_id = %s)',
            made.group_id,
        )
        == 0
    )


@pytest.mark.db
@pytest.mark.asyncio
async def test_only_the_owner_edits_or_deletes_a_group_and_no_list_shows_another_persons(
    super_conn: Any, bound_async_engine: Any
) -> None:
    owner, other = person(super_conn), person(super_conn)
    friend = named(super_conn, 'Friend')
    mine = await groups.create_group(owner, 'Mine', public_ids(friend))
    for attempt in (
        groups.rename_group(other, mine.group_id, 'Taken over'),
        groups.delete_group(other, mine.group_id),
        groups.set_members(other, mine.group_id, []),
    ):
        with pytest.raises(groups.GroupRequestError) as refused:
            await attempt
        assert refused.value.code == 'group_not_found'
    assert await groups.list_groups(other) == []
    after = (await groups.list_groups(owner))[0]
    assert (after.name, [p.user_id for p in after.members]) == ('Mine', [friend[1]])
    with pytest.raises(groups.GroupRequestError) as unknown:
        await groups.delete_group(owner, uuid.uuid4())
    assert unknown.value.code == 'group_not_found'


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_in_a_group_sees_it_only_through_the_albums_shared_with_it(
    super_conn: Any, bound_async_engine: Any
) -> None:
    owner = person(super_conn)
    member = named(super_conn, 'Member')
    team = await groups.create_group(owner, 'Team', [])
    assert await groups.list_groups(member[0]) == []
    lib = library(super_conn, 'ug-groups', owner=owner)
    group_key = super_conn.execute(
        'SELECT group_key FROM user_groups WHERE group_id = %s', (team.group_id,)
    ).fetchone()[0]
    grant(super_conn, lib, group_key=group_key, role=VIEWER)
    assert await credentials.shares_of_person(member[0]) == []
    await groups.set_members(owner, team.group_id, public_ids(member))
    assert [s.share.share_key for s in await credentials.shares_of_person(member[0])] == [lib.share]
    async with groups._person_tx(member[0]) as session:
        assert len(await groups.groups_of(session, member[0])) == 1
    await groups.set_members(owner, team.group_id, [])
    assert await credentials.shares_of_person(member[0]) == []
    await groups.set_members(owner, team.group_id, public_ids(member))
    assert len(await credentials.shares_of_person(member[0])) == 1
    await groups.delete_group(owner, team.group_id)
    assert await credentials.shares_of_person(member[0]) == []
    assert (
        count(super_conn, 'SELECT count(*) FROM share_grants WHERE share_key = %s', lib.share) == 0
    )


@pytest.mark.db
@pytest.mark.asyncio
async def test_only_active_people_are_added_but_a_member_who_was_disabled_stays(
    super_conn: Any, bound_async_engine: Any
) -> None:
    owner = person(super_conn)
    good = named(super_conn, 'Good')
    unwanted = [
        named(super_conn, 'Off', state='disabled'),
        named(super_conn, 'Wait', state='pending', email=None),
        named(super_conn, 'Gone', state='deleted'),
    ]
    team = await groups.create_group(owner, 'Team', public_ids(good))
    for bad in unwanted:
        with pytest.raises(groups.GroupRequestError) as refused:
            await groups.set_members(owner, team.group_id, public_ids(good, bad))
        assert refused.value.code == 'unknown_member'
    for bad_ids in (['not-a-uuid'], [str(uuid.uuid4())]):
        with pytest.raises(groups.GroupRequestError) as refused:
            await groups.create_group(owner, 'Other', bad_ids)
        assert refused.value.code == 'unknown_member'
    assert [g.name for g in await groups.list_groups(owner)] == ['Team']
    super_conn.execute("UPDATE users SET state = 'disabled' WHERE user_key = %s", (good[0],))
    kept = await groups.set_members(owner, team.group_id, public_ids(good))
    assert [p.user_id for p in kept.members] == [good[1]]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_owner_may_be_a_member_of_their_own_group(
    super_conn: Any, bound_async_engine: Any
) -> None:
    owner = named(super_conn, 'Owner')
    team = await groups.create_group(owner[0], 'Me too', public_ids(owner))
    assert [p.user_id for p in team.members] == [owner[1]]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_group_holds_at_most_the_limit_and_the_trigger_is_what_refuses_more(
    super_conn: Any, bound_async_engine: Any
) -> None:
    owner = person(super_conn)
    crowd = [named(super_conn, f'P{n:03d}') for n in range(MAX_GROUP_MEMBERS + 1)]
    team = await groups.create_group(owner, 'Crowd', public_ids(*crowd[:MAX_GROUP_MEMBERS]))
    assert len(team.members) == MAX_GROUP_MEMBERS
    with pytest.raises(groups.GroupRequestError) as refused:
        await groups.set_members(owner, team.group_id, public_ids(*crowd))
    assert refused.value.code == 'group_full'
    with pytest.raises(groups.GroupRequestError) as at_create:
        await groups.create_group(owner, 'Crowd 2', public_ids(*crowd))
    assert at_create.value.code == 'group_full'
    # nothing of the refused writes stays: the full group is as it was, and no second group exists
    still = await groups.list_groups(owner)
    assert [(g.name, len(g.members)) for g in still] == [('Crowd', MAX_GROUP_MEMBERS)]
    swapped = await groups.set_members(owner, team.group_id, public_ids(*crowd[1:]))
    assert len(swapped.members) == MAX_GROUP_MEMBERS


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_group_name_is_one_per_person_whatever_its_case_and_a_person_has_a_bounded_number(
    super_conn: Any, bound_async_engine: Any
) -> None:
    owner, other = person(super_conn), person(super_conn)
    await groups.create_group(owner, 'Family', [])
    await groups.create_group(other, 'family', [])
    with pytest.raises(groups.GroupRequestError) as same:
        await groups.create_group(owner, 'FAMILY', [])
    assert same.value.code == 'group_name_taken'
    second = await groups.create_group(owner, 'Friends', [])
    with pytest.raises(groups.GroupRequestError) as renamed:
        await groups.rename_group(owner, second.group_id, 'family')
    assert renamed.value.code == 'group_name_taken'
    super_conn.execute(
        "INSERT INTO user_groups (owner_user_key, name) SELECT %s, 'bulk' || n FROM generate_series(1, %s) n",
        (owner, MAX_GROUPS_PER_PERSON - 2),
    )
    with pytest.raises(groups.GroupRequestError) as many:
        await groups.create_group(owner, 'One too many', [])
    assert many.value.code == 'too_many_groups'


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_people_search_needs_two_characters_answers_twenty_at_most_and_never_an_address(
    super_conn: Any, bound_async_engine: Any
) -> None:
    prefix = f'Zq{uuid.uuid4().hex[:6]}'
    for n in range(PEOPLE_FOUND_MAX + 5):
        named(super_conn, f'{prefix} {n:02d}', email=f'secret{n}@mail.example.org')
    for refused in ('', ' ', 'Z', ' z '):
        with pytest.raises(directory.PeopleRequestError) as short:
            await directory.search(refused)
        assert short.value.code == 'query_too_short'
    found = await directory.search(prefix.lower())
    assert len(found) == PEOPLE_FOUND_MAX
    assert [p.display_name for p in found] == sorted((p.display_name for p in found), key=str.lower)
    for pick in found:
        assert pick.address_hint is not None
        assert pick.address_hint.startswith('s***@')
        assert 'secret' not in repr(pick)
    assert await directory.search('secret') == []  # an address is never searched
    assert await directory.search('mail.example') == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_people_search_finds_active_people_only_and_takes_a_wildcard_literally(
    super_conn: Any, bound_async_engine: Any
) -> None:
    tag = uuid.uuid4().hex[:6]
    live = named(super_conn, f'Ki{tag} live')
    for state in ('disabled', 'pending', 'deleting'):
        named(super_conn, f'Ki{tag} {state}', state=state)
    named(super_conn, f'Ki{tag}%odd')
    assert [p.user_id for p in await directory.search(f'ki{tag} l')] == [live[1]]
    assert [p.display_name for p in await directory.search(f'Ki{tag}%')] == [f'Ki{tag}%odd']
    assert await directory.search('%%') == []
    assert await directory.search('__') == []
    no_address = named(super_conn, f'Ki{tag} blank')
    super_conn.execute('UPDATE users SET email = NULL WHERE user_key = %s', (no_address[0],))
    hints = {p.user_id: p.address_hint for p in await directory.search(f'Ki{tag} b')}
    assert hints == {no_address[1]: None}
