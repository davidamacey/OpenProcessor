"""The album share repository (chapter 15 INTERFACE section 4, statements S4 and S5, lane L-AL).

Database tier (``-m db``, pending the wave run): each case runs the repository as the application role under
the actor that calls it in production (the owner for the dialog, the share's own actor for a recipient's act),
so row security is part of every result.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from _accounts_rows import person
from _sharing_rows import exit_row, group, group_member

from src.db.repos import album_shares as repo
from src.db.session import async_session_factory, bind_user_actor, project_tx, share_actor
from src.domain.share_words import CONTRIBUTOR, EDITOR, VIEWER
from src.services.sharing import credentials


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from _share_world import Shared

pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@asynccontextmanager
async def owner_tx(s: Shared) -> AsyncIterator[Any]:
    with bind_user_actor(s.lib.owner):
        async with async_session_factory()() as session, project_tx(session, s.lib.project):
            yield session


@asynccontextmanager
async def recipient_tx(s: Shared, user: int) -> AsyncIterator[Any]:
    with share_actor('album', s.lib.share, user):
        async with async_session_factory()() as session, project_tx(session, s.lib.project):
            yield session


async def test_an_album_has_one_share_however_many_callers_make_it(shared: Shared) -> None:
    project = shared.world['project']
    async with owner_tx(shared) as session:
        found = await repo.share_of_album(session, project, shared.lib.album)
        again = await repo.ensure_share(
            session, project, shared.lib.album, details='drop', created_by=shared.lib.owner
        )
    assert found is not None
    assert (again.share_key, again.details) == (found.share_key, 'keep')
    assert found.share_id == shared.share_id


async def test_a_new_album_is_shared_with_the_asked_details_and_the_default_switches(
    shared: Shared,
) -> None:
    project = shared.world['project']
    album = shared.conn.execute(
        'INSERT INTO entities (project_id, kind) VALUES (%s, %s) RETURNING entity_key',
        (project, 'album'),
    ).fetchone()[0]
    async with owner_tx(shared) as session:
        assert await repo.share_of_album(session, project, album) is None
        made = await repo.ensure_share(
            session, project, album, details='coarse', created_by=shared.lib.owner
        )
    assert (made.details, made.allow_download, made.comments_enabled) == ('coarse', True, True)
    row = shared.conn.execute(
        'SELECT created_by_user_key FROM album_shares WHERE share_key = %s', (made.share_key,)
    ).fetchone()
    assert row[0] == shared.lib.owner


async def test_a_second_grant_to_one_person_changes_the_role_and_keeps_one_grant(
    shared: Shared,
) -> None:
    sam = person(shared.conn)
    async with owner_tx(shared) as session:
        first = await repo.put_grant(
            session, shared.lib.project, shared.lib.share, user_key=sam, group_key=None,
            role=VIEWER, created_by=shared.lib.owner,
        )  # fmt: skip
        second = await repo.put_grant(
            session, shared.lib.project, shared.lib.share, user_key=sam, group_key=None,
            role=EDITOR, created_by=shared.lib.owner,
        )  # fmt: skip
        listed = await repo.grants_of_share(session, shared.lib.share)
    assert (first.created, second.created) == (True, False)
    assert first.grant_id == second.grant_id
    mine = [g for g in listed if g.grantee_user_key == sam]
    assert [(g.role, g.group_id, g.n_members) for g in mine] == [(EDITOR, None, None)]
    assert {g.grantee_user_key for g in listed} == {shared.alice, sam}


async def test_a_group_grant_is_listed_with_the_groups_name_and_its_people(shared: Shared) -> None:
    team = group(shared.conn, shared.lib.owner, 'Family')
    for _ in range(3):
        group_member(shared.conn, team, person(shared.conn))
    async with owner_tx(shared) as session:
        wrote = await repo.put_grant(
            session, shared.lib.project, shared.lib.share, user_key=None, group_key=team,
            role=CONTRIBUTOR, created_by=shared.lib.owner,
        )  # fmt: skip
        listed = await repo.grants_of_share(session, shared.lib.share)
        one = await repo.grant_of_share(session, shared.lib.share, wrote.grant_id)
    row = next(g for g in listed if g.group_name == 'Family')
    assert (row.n_members, row.role, row.grantee_user_key) == (3, CONTRIBUTOR, None)
    assert one == row


async def test_a_grant_of_another_share_is_not_this_shares_grant(shared: Shared) -> None:
    other = shared.conn.execute(
        'INSERT INTO entities (project_id, kind) VALUES (%s, %s) RETURNING entity_key',
        (shared.world['project'], 'album'),
    ).fetchone()[0]
    async with owner_tx(shared) as session:
        elsewhere = await repo.ensure_share(
            session, shared.world['project'], other, details='keep', created_by=shared.lib.owner
        )
        grant_id = (await repo.grants_of_share(session, shared.lib.share))[0].grant_id
        assert await repo.grant_of_share(session, elsewhere.share_key, grant_id) is None
        assert not await repo.set_grant_role(session, elsewhere.share_key, grant_id, EDITOR)
        assert not await repo.delete_grant(session, elsewhere.share_key, grant_id)
        assert await repo.delete_grant(session, shared.lib.share, grant_id)


async def test_stopping_the_share_takes_its_grants_exit_rows_and_contributions_with_it(
    shared: Shared,
) -> None:
    exit_row(shared.conn, shared.lib, person(shared.conn))
    shared.sql(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, contributor_user_key) '
        'VALUES (%s, %s, %s, %s)',
        shared.lib.share, shared.key(0), shared.lib.project, shared.alice,
    )  # fmt: skip
    async with owner_tx(shared) as session:
        await repo.delete_share(session, shared.lib.share)
    for table in ('share_grants', 'share_grant_exits', 'share_contributions'):
        count = shared.conn.execute(
            f'SELECT count(*) FROM {table} WHERE share_key = %s', (shared.lib.share,)
        ).fetchone()[0]
        assert count == 0, table


async def test_a_person_who_holds_a_direct_grant_leaves_by_deleting_it(shared: Shared) -> None:
    async with recipient_tx(shared, shared.alice) as session:
        assert not await repo.holds_group_grant(session, shared.lib.share, shared.alice)
        assert await repo.delete_direct_grant(session, shared.lib.share, shared.alice)
        assert not await repo.delete_direct_grant(session, shared.lib.share, shared.alice)
    assert await credentials.role_of(shared.lib.share, shared.alice) is None


async def test_a_member_of_a_granted_group_leaves_with_an_exit_row_and_keeps_the_group(
    shared: Shared,
) -> None:
    team = group(shared.conn, shared.lib.owner, 'Cousins')
    kim = person(shared.conn)
    group_member(shared.conn, team, kim)
    async with owner_tx(shared) as session:
        await repo.put_grant(
            session, shared.lib.project, shared.lib.share, user_key=None, group_key=team,
            role=VIEWER, created_by=shared.lib.owner,
        )  # fmt: skip
    assert await credentials.role_of(shared.lib.share, kim) == VIEWER
    async with recipient_tx(shared, kim) as session:
        assert await repo.holds_group_grant(session, shared.lib.share, kim)
        assert not await repo.delete_direct_grant(session, shared.lib.share, kim)
        await repo.put_exit(session, shared.lib.project, shared.lib.share, kim)
        await repo.put_exit(session, shared.lib.project, shared.lib.share, kim)
    assert await credentials.role_of(shared.lib.share, kim) is None
    kept = shared.conn.execute(
        'SELECT count(*) FROM user_group_members WHERE group_key = %s AND user_key = %s',
        (team, kim),
    ).fetchone()[0]
    assert kept == 1
    async with owner_tx(shared) as session:
        await repo.put_grant(
            session, shared.lib.project, shared.lib.share, user_key=kim, group_key=None,
            role=VIEWER, created_by=shared.lib.owner,
        )  # fmt: skip
    assert await credentials.role_of(shared.lib.share, kim) == VIEWER


async def _removable(shared: Shared, user: int, ids: list[str], *, mine: bool) -> dict[Any, int]:
    import uuid

    async with recipient_tx(shared, shared.alice) as session:
        from src.services.library.memories.eligibility import shared_eligibility

        rule = await shared_eligibility(session, shared.lib.project)
        return await repo.removable_photos(
            session,
            shared.lib.project,
            album=shared.lib.album,
            share_key=shared.lib.share,
            user_key=user,
            where_shared=rule.where_shared,
            params=rule.params,
            image_ids=[uuid.UUID(i) for i in ids],
            only_mine=mine,
        )


async def test_a_contributor_may_take_out_only_what_they_added_and_an_editor_any_shared_photo(
    shared: Shared,
) -> None:
    shared.sql(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, contributor_user_key) '
        'VALUES (%s, %s, %s, %s)',
        shared.lib.share, shared.key(1), shared.lib.project, shared.alice,
    )  # fmt: skip
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(3))
    ids = shared.ids([0, 1, 3])
    mine = await _removable(shared, shared.alice, ids, mine=True)
    anyone = await _removable(shared, shared.alice, ids, mine=False)
    outside = shared.world['ids'][shared.key(7)]
    nobody = await _removable(shared, shared.alice, [outside], mine=False)
    assert list(mine.values()) == [shared.key(1)]
    assert sorted(anyone.values()) == sorted([shared.key(0), shared.key(1)])
    assert nobody == {}


async def test_forgetting_a_contribution_leaves_the_other_photos_credits(shared: Shared) -> None:
    for i in (0, 1):
        shared.sql(
            'INSERT INTO share_contributions (share_key, photo_key, project_id, '
            'contributor_user_key) VALUES (%s, %s, %s, %s)',
            shared.lib.share, shared.key(i), shared.lib.project, shared.alice,
        )  # fmt: skip
    async with owner_tx(shared) as session:
        await repo.forget_contributions(session, shared.lib.share, [shared.key(0)])
        await repo.forget_contributions(session, shared.lib.share, [])
    left = shared.conn.execute(
        'SELECT photo_key FROM share_contributions WHERE share_key = %s', (shared.lib.share,)
    ).fetchall()
    assert [r[0] for r in left] == [shared.key(1)]
