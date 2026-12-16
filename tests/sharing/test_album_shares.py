"""The album share repository (chapter 15 INTERFACE section 4, statements S4 and S5, lane L-AL).

Database tier (``-m db``, pending the wave run): each case runs the repository as the application role under
the actor that calls it in production (the owner for the dialog, the share's own actor for a recipient's act),
so row security is part of every result.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _accounts_rows import person
from _sharing_rows import exit_row, group, group_member
from test_album_roles import Roles, as_person, base, code_of, make_client, slug_of, wire_album

from src.db.repos import album_shares as repo
from src.db.session import async_session_factory, bind_user_actor, project_tx, share_actor
from src.domain.share_words import (
    CONTRIBUTOR,
    EDITOR,
    NOTHING_SHARED_WITH_ME_WORDS,
    PERSON_LEFT_NAME,
    VIEWER,
)
from src.services.sharing import albums, credentials
from src.services.sharing.email import outbox
from tests._server_settings_fake import mail_enabled


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from _share_world import Shared
    from fastapi.testclient import TestClient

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


async def test_a_link_made_share_takes_the_links_download_switch_and_an_existing_share_keeps_its_own(
    shared: Shared,
) -> None:
    project = shared.world['project']
    album = shared.conn.execute(
        'INSERT INTO entities (project_id, kind) VALUES (%s, %s) RETURNING entity_key',
        (project, 'album'),
    ).fetchone()[0]
    async with owner_tx(shared) as session:
        made = await repo.ensure_share(
            session,
            project,
            album,
            details='keep',
            created_by=shared.lib.owner,
            allow_download=False,
        )
        again = await repo.ensure_share(
            session,
            project,
            album,
            details='drop',
            created_by=shared.lib.owner,
            allow_download=True,
        )
    assert (made.allow_download, again.allow_download) == (False, False)
    assert again.share_key == made.share_key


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


# --- the owner's dialog, through the routes -------------------------------------------------------------


@pytest.fixture
def client(shared: Shared, api_async_engine: None, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The app runs on the client's portal thread, which does not inherit the test's bound engine."""
    return make_client(shared, monkeypatch)


@pytest.fixture
def roles(shared: Shared) -> Roles:
    return Roles(shared)


@pytest.fixture
def mail_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(outbox, 'email_enabled', mail_enabled)


def share_url(shared: Shared, suffix: str = '') -> str:
    return f'/curation/projects/{slug_of(shared)}/library/albums/{wire_album(shared)}/share{suffix}'


def user_id(shared: Shared, key: int) -> str:
    return str(
        shared.conn.execute('SELECT id FROM users WHERE user_key = %s', (key,)).fetchone()[0]
    )


def mails(shared: Shared) -> list[tuple[int, str]]:
    """The ``album_shared`` rows of this share (the database holds the rows of the tests before)."""
    rows = shared.conn.execute(
        "SELECT user_key, kind FROM notification_outbox WHERE kind = 'album_shared' "
        "AND payload->>'share_id' = %s ORDER BY user_key",
        (str(shared.share_id),),
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def test_the_dialog_offers_every_role_and_choice_with_its_words_and_the_policys_verdict(
    client: TestClient, shared: Shared
) -> None:
    shared.sql(
        'INSERT INTO project_settings (project_id, location_policy, updated_by) '
        "VALUES (%s, 'store_coarse', 'test') ON CONFLICT (project_id) DO UPDATE SET location_policy = 'store_coarse'",
        shared.lib.project,
    )
    answer = client.get(
        f'/curation/projects/{slug_of(shared)}/library/shares/choices',
        headers=as_person(shared.lib.owner),
    )
    assert answer.status_code == 200
    body = answer.json()
    assert [r['value'] for r in body['roles']] == [VIEWER, CONTRIBUTOR, EDITOR]
    assert all(r['label'] and r['help'] for r in body['roles'])
    verdict = {d['value']: (d['allowed'], d['default']) for d in body['details']}
    assert verdict == {
        'keep': (False, False),
        'coarse': (True, True),
        'drop': (True, False),
        'strip': (True, False),
    }
    assert next(d for d in body['details'] if d['value'] == 'keep')['reason']
    assert [e['days'] for e in body['expiries'] if e['default']] == [30]
    assert body['limits']['grants_max'] == 500
    assert body['public_url_state'] in ('missing', 'this_device_only', 'https')


def test_a_policy_that_keeps_no_position_makes_strip_and_drop_the_only_choices(
    client: TestClient, shared: Shared
) -> None:
    shared.sql(
        'INSERT INTO project_settings (project_id, location_policy, updated_by) '
        "VALUES (%s, 'drop', 'test') ON CONFLICT (project_id) DO UPDATE SET location_policy = 'drop'",
        shared.lib.project,
    )
    owner = as_person(shared.lib.owner)
    choices = client.get(
        f'/curation/projects/{slug_of(shared)}/library/shares/choices', headers=owner
    ).json()
    assert {d['value'] for d in choices['details'] if d['allowed']} == {'drop', 'strip'}
    assert [d['value'] for d in choices['details'] if d['default']] == ['drop']
    refused = client.put(
        share_url(shared),
        json={'details': 'keep', 'allow_download': True, 'comments_enabled': True},
        headers=owner,
    )
    assert (refused.status_code, code_of(refused)) == (422, 'share_details_refused')
    ok = client.put(
        share_url(shared),
        json={'details': 'strip', 'allow_download': False, 'comments_enabled': False},
        headers=owner,
    )
    assert ok.status_code == 200
    assert ok.json()['settings'] == {
        'details': 'strip',
        'allow_download': False,
        'comments_enabled': False,
        'include_plate_text': False,
    }
    row = shared.conn.execute(
        'SELECT details, allow_download, comments_enabled FROM album_shares WHERE share_key = %s',
        (shared.lib.share,),
    ).fetchone()
    assert row == ('strip', False, False)


def test_the_plate_text_switch_is_saved_with_the_settings_and_a_put_without_it_turns_it_off(
    client: TestClient, shared: Shared
) -> None:
    owner = as_person(shared.lib.owner)
    base_body = {'details': 'strip', 'allow_download': True, 'comments_enabled': True}
    on = client.put(
        share_url(shared), json={**base_body, 'include_plate_text': True}, headers=owner
    )
    assert on.status_code == 200
    assert on.json()['settings']['include_plate_text'] is True
    assert client.get(share_url(shared), headers=owner).json()['settings']['include_plate_text']
    stored = shared.conn.execute(
        'SELECT include_plate_text FROM album_shares WHERE share_key = %s', (shared.lib.share,)
    ).fetchone()
    assert stored == (True,)
    off = client.put(share_url(shared), json=base_body, headers=owner)
    assert off.json()['settings']['include_plate_text'] is False


@pytest.mark.parametrize(
    ('origin', 'state', 'has_words'),
    [
        (None, 'missing', True),
        ('https://photos.example.org', 'https', False),
        ('http://localhost:4603', 'this_device_only', True),
        ('http://photos.example.org', 'missing', True),
    ],
)
def test_the_public_address_is_missing_secure_or_this_computer_only(
    monkeypatch: pytest.MonkeyPatch, origin: str | None, state: str, has_words: bool
) -> None:
    monkeypatch.setattr(albums, 'account_settings', lambda: SimpleNamespace(public_origin=origin))
    address, found, sentence = albums.public_address()
    assert (address, found, sentence is not None) == (
        origin if state != 'missing' else None,
        state,
        has_words,
    )


def test_an_album_that_is_not_shared_is_served_with_the_default_settings_and_no_grants(
    client: TestClient, shared: Shared
) -> None:
    shared.sql('DELETE FROM album_shares WHERE share_key = %s', shared.lib.share)
    body = client.get(share_url(shared), headers=as_person(shared.lib.owner)).json()
    assert (body['shared'], body['share_id'], body['grants']) == (False, None, [])
    assert body['settings'] == {
        'details': 'coarse',
        'allow_download': True,
        'comments_enabled': True,
        'include_plate_text': False,
    }
    assert body['not_shared']['total'] == 0


def test_the_owner_sees_the_grants_with_names_and_what_the_share_leaves_out_by_reason(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(1))
    shared.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', shared.key(2))
    shared.sql("UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", shared.key(3))
    body = client.get(share_url(shared), headers=as_person(shared.lib.owner)).json()
    assert body['shared'] is True
    assert body['share_id'] == str(shared.share_id)
    names = {g['name']: (g['role'], g['user_id']) for g in body['grants']}
    assert names['Alice'] == (CONTRIBUTOR, user_id(shared, shared.alice))
    left = {r['kind']: r['count'] for r in body['not_shared']['reasons']}
    assert left == {'not_shown': 2}  # a video is shared now
    assert body['not_shared']['total'] == 2


def test_a_new_grantee_gets_one_album_shared_row_and_an_existing_one_gets_none(
    client: TestClient, shared: Shared, mail_on: None
) -> None:
    sam = person(shared.conn)
    owner = as_person(shared.lib.owner)
    first = client.post(
        share_url(shared, '/grants'),
        json={'user_id': user_id(shared, sam), 'role': VIEWER},
        headers=owner,
    )
    assert first.status_code == 200
    assert mails(shared) == [(sam, 'album_shared')]
    again = client.post(
        share_url(shared, '/grants'),
        json={'user_id': user_id(shared, sam), 'role': EDITOR},
        headers=owner,
    )
    assert again.status_code == 200
    mine = [g for g in again.json()['grants'] if g['user_id'] == user_id(shared, sam)]
    assert [g['role'] for g in mine] == [EDITOR]
    assert mails(shared) == [(sam, 'album_shared')]
    payload = shared.conn.execute(
        'SELECT payload FROM notification_outbox WHERE user_key = %s', (sam,)
    ).fetchone()[0]
    assert payload['share_id'] == str(shared.share_id)
    assert set(payload) == {'share_id', 'by'}


def test_a_group_grant_tells_each_member_once_but_not_the_owner_and_not_a_person_already_told(
    client: TestClient, shared: Shared, mail_on: None
) -> None:
    owner = as_person(shared.lib.owner)
    team = group(shared.conn, shared.lib.owner, 'Family')
    people = [person(shared.conn) for _ in range(3)]
    for who in (*people, shared.lib.owner):
        group_member(shared.conn, team, who)
    told = client.post(
        share_url(shared, '/grants'),
        json={'user_id': user_id(shared, people[0]), 'role': VIEWER},
        headers=owner,
    )
    assert told.status_code == 200
    group_id = str(
        shared.conn.execute(
            'SELECT group_id FROM user_groups WHERE group_key = %s', (team,)
        ).fetchone()[0]
    )
    done = client.post(
        share_url(shared, '/grants'),
        json={'group_id': group_id, 'role': CONTRIBUTOR},
        headers=owner,
    )
    assert done.status_code == 200
    row = next(g for g in done.json()['grants'] if g['group_id'] == group_id)
    assert (row['name'], row['n_members'], row['user_id']) == ('Family', 4, None)
    assert mails(shared) == sorted((p, 'album_shared') for p in people)


def test_a_grant_to_the_owner_a_stranger_or_a_group_that_is_not_the_owners_is_refused(
    client: TestClient, shared: Shared
) -> None:
    owner = as_person(shared.lib.owner)
    disabled = person(shared.conn, state='disabled')
    other = group(shared.conn, person(shared.conn), 'Not mine')
    other_id = str(
        shared.conn.execute(
            'SELECT group_id FROM user_groups WHERE group_key = %s', (other,)
        ).fetchone()[0]
    )
    cases = {
        'self': ({'user_id': user_id(shared, shared.lib.owner), 'role': VIEWER}, 'share_self'),
        'nobody': ({'user_id': str(uuid.uuid4()), 'role': VIEWER}, 'share_unknown_user'),
        'disabled': ({'user_id': user_id(shared, disabled), 'role': VIEWER}, 'share_unknown_user'),
        'foreign group': ({'group_id': other_id, 'role': VIEWER}, 'share_unknown_user'),
    }
    for name, (body, code) in cases.items():
        answer = client.post(share_url(shared, '/grants'), json=body, headers=owner)
        assert (answer.status_code, code_of(answer)) == (422, code), name
    assert mails(shared) == []


def test_changing_and_ending_a_grant_hold_at_the_persons_next_request_and_are_audited(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    owner = as_person(shared.lib.owner)
    grant_id = next(
        g['grant_id']
        for g in client.get(share_url(shared), headers=owner).json()['grants']
        if g['user_id'] == user_id(shared, roles.viewer)
    )
    revision = client.get(base(shared), headers=as_person(roles.viewer)).json()['revision']
    refused = client.patch(
        base(shared),
        json={'title': 'x', 'expected_revision': revision},
        headers=as_person(roles.viewer),
    )
    assert refused.status_code == 403
    changed = client.patch(
        share_url(shared, f'/grants/{grant_id}'), json={'role': EDITOR}, headers=owner
    )
    assert changed.status_code == 200
    ok = client.patch(
        base(shared),
        json={'title': 'x', 'expected_revision': revision},
        headers=as_person(roles.viewer),
    )
    assert ok.status_code == 200
    ended = client.delete(share_url(shared, f'/grants/{grant_id}'), headers=owner)
    assert ended.status_code == 200
    assert client.get(base(shared), headers=as_person(roles.viewer)).status_code == 404
    missing = client.delete(share_url(shared, f'/grants/{grant_id}'), headers=owner)
    assert (missing.status_code, code_of(missing)) == (404, 'not_found')
    kinds = [
        r[0]
        for r in shared.conn.execute(
            "SELECT kind FROM audit_events WHERE detail->>'share_id' = %s ORDER BY id",
            (str(shared.share_id),),
        ).fetchall()
    ]
    assert kinds == ['share_grant_changed', 'share_revoked']


def test_a_person_added_to_a_granted_group_sees_the_album_at_once_and_one_removed_loses_it(
    client: TestClient, shared: Shared
) -> None:
    team = group(shared.conn, shared.lib.owner, 'Cousins')
    shared.sql(
        'INSERT INTO share_grants (project_id, share_key, grantee_group_key, role) VALUES (%s, %s, %s, %s)',
        shared.lib.project, shared.lib.share, team, VIEWER,
    )  # fmt: skip
    kim = person(shared.conn)
    assert client.get(base(shared), headers=as_person(kim)).status_code == 404
    group_member(shared.conn, team, kim)
    assert client.get(base(shared), headers=as_person(kim)).status_code == 200
    listed = client.get('/curation/shared', headers=as_person(kim)).json()
    assert [a['role'] for a in listed['albums']] == [VIEWER]
    shared.sql('DELETE FROM user_group_members WHERE group_key = %s AND user_key = %s', team, kim)
    assert client.get(base(shared), headers=as_person(kim)).status_code == 404


def test_shared_with_me_lists_the_album_by_role_and_says_so_when_there_is_none(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    mine = client.get('/curation/shared', headers=as_person(roles.editor)).json()
    assert mine['sentence'] is None
    (album,) = mine['albums']
    assert (album['title'], album['role'], album['role_label'], album['photo_count']) == (
        'Trip',
        EDITOR,
        'Editor',
        6,
    )
    assert album['share_id'] == str(shared.share_id)
    assert (album['can_edit'], album['can_remove_any']) == (True, True)
    nothing = client.get('/curation/shared', headers=as_person(roles.stranger)).json()
    assert (nothing['albums'], nothing['sentence']) == ([], NOTHING_SHARED_WITH_ME_WORDS)


def test_a_disabled_owners_share_answers_404_to_every_recipient_and_is_not_listed(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    shared.sql("UPDATE users SET state = 'disabled' WHERE user_key = %s", shared.lib.owner)
    for user in (roles.viewer, roles.contributor, roles.editor):
        answer = client.get(base(shared), headers=as_person(user))
        assert (answer.status_code, code_of(answer)) == (404, 'share_not_found')
        assert client.get('/curation/shared', headers=as_person(user)).json()['albums'] == []


def test_a_grantee_the_directory_no_longer_knows_is_served_as_a_person_who_left() -> None:
    now = dt.datetime.now(dt.UTC)
    row = repo.GrantRow(uuid.uuid4(), 99, None, None, None, VIEWER, now)
    wire = albums._wire_grant(row, {})
    assert (wire.name, wire.user_id, wire.group_id) == (PERSON_LEFT_NAME, None, None)


def test_the_favourites_album_cannot_be_shared(client: TestClient, shared: Shared) -> None:
    favourites = str(albums_favourites(shared))
    answer = client.put(
        f'/curation/projects/{slug_of(shared)}/library/albums/{favourites}/share',
        json={'details': 'drop', 'allow_download': True, 'comments_enabled': True},
        headers=as_person(shared.lib.owner),
    )
    assert (answer.status_code, code_of(answer)) == (409, 'read_only')


def albums_favourites(shared: Shared) -> str:
    from src.services.library import albums as library_albums_service

    return library_albums_service.favourites_album_id(shared.lib.project)
