"""What each role of an album share may do, through the real routes (chapter 15 INTERFACE sections 5, 11 and 12,
lane L-AL).

Database tier (``-m db``, pending the wave run). The app is the share routers on the real access tables, the real
guard and the real services over a real PostgreSQL as the application role; only the sign-in is the test's (a
header names the person, and the real ``_authorize`` judges the route class against them). A weaker role gets
403 ``share_role_missing`` (the person already holds the album), a person with no share the one 404.

``make_client`` is the harness ``test_album_authz`` reuses.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import pytest
from _accounts_rows import person
from _share_registry import ConfigStore, Registry
from _sharing_rows import group, group_member
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient

from src.core.auth import AccessRules, Principal, _authorize, install_account_access, request_class
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db.session import bind_user_actor
from src.domain.access import SCOPES
from src.domain.share_words import CONTRIBUTOR, EDITOR, SHARE_ROLE_MISSING_WORDS, VIEWER
from src.routers._access import required_scope, route_class
from src.routers.curation import _project_deps
from src.routers.curation._project_deps import bind_path_project
from src.routers.curation.sharing import owner, recipient
from src.services.accounts import AccountRefusalError, source_roots
from src.services.library import operations


if TYPE_CHECKING:
    from _share_world import Shared

USER = 'x-test-user'
KEY = 'x-test-key'
"""Headers of the test's sign-in: the person's key, and (for an API key) the scopes and library it holds."""


async def _sign_in(request: Request) -> AsyncIterator[None]:
    """Stands in for ``authenticate``: the person named by a header, judged by the real ``_authorize``."""
    request.state.principal = None
    request.state.session_record = None
    request.state.link_session = None
    named = request.headers.get(USER)
    if named is None:
        raise AccountRefusalError(401, 'not_signed_in')
    key = request.headers.get(KEY)
    scopes = frozenset(SCOPES if key is None else key.split(',')[0].split('+'))
    limited = None if key is None or ',' not in key else uuid.UUID(key.split(',')[1])
    role = 'admin' if request.headers.get('x-test-admin') else 'user'
    principal = Principal(
        kind='user',
        scopes=scopes,
        user_key=int(named),
        user_id=uuid.uuid4(),
        role=role,  # type: ignore[arg-type]  # one of the two
        session_key=1 if key is None else None,
        project_id=limited,
    )
    klass, template = request_class(request)
    _authorize(request, principal, klass, request.method, template)
    request.state.principal = principal
    with bind_user_actor(int(named)):
        yield


def make_client(shared: Shared, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The recipient and owner routers of album shares on the real tables, over the test's library."""
    monkeypatch.setattr(_project_deps, 'get_project_registry', Registry)
    monkeypatch.setattr('src.services.config_store.get_config_store', ConfigStore)

    async def no_limit(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(source_roots, 'limit_for', no_limit)
    app = FastAPI(dependencies=[Depends(_sign_in)])
    install_account_access(app, AccessRules(route_class=route_class, required_scope=required_scope))
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.include_router(recipient.router, prefix='/curation')
    app.include_router(
        owner.router,
        prefix='/curation/projects/{project}',
        dependencies=[Depends(bind_path_project)],
    )
    return TestClient(app)


def slug_of(shared: Shared) -> str:
    return shared.conn.execute(
        'SELECT slug FROM projects WHERE id = %s', (shared.lib.project,)
    ).fetchone()[0]


def wire_album(shared: Shared) -> str:
    return str(
        shared.conn.execute(
            'SELECT entity_id FROM entities WHERE entity_key = %s', (shared.lib.album,)
        ).fetchone()[0]
    )


def as_person(user: int, **more: str) -> dict[str, str]:
    return {USER: str(user), **more}


class Roles:
    """The people of one share: Alice a contributor (made by ``make_share``), a viewer and an editor."""

    def __init__(self, shared: Shared) -> None:
        self.shared = shared
        self.contributor = shared.alice
        self.viewer = self._grant(VIEWER)
        self.editor = self._grant(EDITOR)
        self.stranger = person(shared.conn)

    def _grant(self, role: str) -> int:
        who = person(self.shared.conn)
        self.shared.conn.execute(
            'INSERT INTO share_grants (project_id, share_key, grantee_user_key, role) '
            'VALUES (%s, %s, %s, %s)',
            (self.shared.lib.project, self.shared.lib.share, who, role),
        )
        return who


@pytest.fixture
def roles(shared: Shared) -> Roles:
    return Roles(shared)


@pytest.fixture
def client(shared: Shared, api_async_engine: None, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The app runs on the client's portal thread, which does not inherit the test's bound engine."""
    return make_client(shared, monkeypatch)


def base(shared: Shared) -> str:
    return f'/curation/shared/albums/{shared.share_id}'


def code_of(answer: Any) -> str | None:
    body = answer.json()
    detail = body.get('detail') if isinstance(body, dict) else None
    return detail.get('error') if isinstance(detail, dict) else None


def album_revision(client: TestClient, shared: Shared, user: int) -> int:
    return client.get(base(shared), headers=as_person(user)).json()['revision']


pytestmark = [pytest.mark.db]


# --- reading: every role sees the album the same way -------------------------------------------------------


def test_every_role_reads_the_album_its_photos_and_a_photo_and_a_stranger_reads_nothing(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    for user in (roles.viewer, roles.contributor, roles.editor):
        album = client.get(base(shared), headers=as_person(user))
        assert album.status_code == 200
        body = album.json()
        assert (body['title'], body['photo_count'], body['owner_name']) == ('Trip', 6, 'Sam')
        assert album.headers['cache-control'] == 'no-store'
        page = client.get(f'{base(shared)}/photos', params={'limit': 4}, headers=as_person(user))
        assert page.status_code == 200
        assert [p['image_id'] for p in page.json()['photos']] == shared.ids([0, 1, 2, 3])
        detail = client.get(f'{base(shared)}/photos/{shared.ids([0])[0]}', headers=as_person(user))
        assert detail.status_code == 200
        assert '/projects/' not in str(page.json()['photos'][0]['thumbnail_url'])
    for url in (
        base(shared),
        f'{base(shared)}/photos',
        f'{base(shared)}/photos/{shared.ids([0])[0]}',
    ):
        refused = client.get(url, headers=as_person(roles.stranger))
        assert (refused.status_code, code_of(refused)) == (404, 'share_not_found')


def test_the_served_flags_follow_the_role(client: TestClient, shared: Shared, roles: Roles) -> None:
    flags = {}
    for name, user in (
        ('viewer', roles.viewer),
        ('contributor', roles.contributor),
        ('editor', roles.editor),
    ):
        body = client.get(base(shared), headers=as_person(user)).json()
        flags[name] = (
            body['role'],
            body['can_add'],
            body['can_edit'],
            body['can_remove_any'],
            body['can_leave'],
        )
    assert flags == {
        'viewer': (VIEWER, False, False, False, True),
        'contributor': (CONTRIBUTOR, True, False, False, True),
        'editor': (EDITOR, True, True, True, True),
    }


# --- an editor's acts: the library's own functions, as the editor ---------------------------------------


def test_only_an_editor_edits_the_album_and_the_edit_is_the_librarys_own_operation_under_his_name(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    revision = album_revision(client, shared, roles.editor)
    for user in (roles.viewer, roles.contributor):
        refused = client.patch(
            base(shared),
            json={'title': 'Mine', 'expected_revision': revision},
            headers=as_person(user),
        )
        assert (refused.status_code, code_of(refused)) == (403, 'share_role_missing')
        assert refused.json()['detail']['message'] == SHARE_ROLE_MISSING_WORDS
    done = client.patch(
        base(shared),
        json={'title': 'Lisbon', 'description': 'Spring', 'expected_revision': revision},
        headers=as_person(roles.editor),
    )
    assert done.status_code == 200
    assert (done.json()['title'], done.json()['description']) == ('Lisbon', 'Spring')
    stale = client.patch(
        base(shared),
        json={'title': 'Again', 'expected_revision': revision},
        headers=as_person(roles.editor),
    )
    assert (stale.status_code, code_of(stale)) == (409, 'revision_conflict')
    actors = shared.conn.execute(
        'SELECT DISTINCT c.actor_user_key FROM claims c JOIN label_operations o ON o.id = c.op_id '
        "WHERE o.project_id = %s AND o.kind = 'album_edit'",
        (shared.lib.project,),
    ).fetchall()
    assert [a[0] for a in actors] == [roles.editor]


def test_an_editors_reorder_is_in_the_operations_log_and_the_owner_can_undo_it(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    import asyncio

    first = shared.ids([0])[0]
    last = shared.ids([5])[0]
    revision = album_revision(client, shared, roles.editor)
    for user in (roles.viewer, roles.contributor):
        refused = client.put(
            f'{base(shared)}/order',
            json={'image_ids': [last], 'after_image_id': None, 'expected_revision': revision},
            headers=as_person(user),
        )
        assert (refused.status_code, code_of(refused)) == (403, 'share_role_missing')
    moved = client.put(
        f'{base(shared)}/order',
        json={'image_ids': [last], 'after_image_id': None, 'expected_revision': revision},
        headers=as_person(roles.editor),
    )
    assert moved.status_code == 200
    page = client.get(f'{base(shared)}/photos', headers=as_person(roles.viewer)).json()
    assert page['photos'][0]['image_id'] == last
    op = shared.conn.execute(
        'SELECT o.id, array_agg(DISTINCT c.actor_user_key) FROM label_operations o '
        "JOIN claims c ON c.op_id = o.id WHERE o.project_id = %s AND o.kind = 'album_edit' "
        "AND o.params ? 'reorder' GROUP BY o.id",
        (shared.lib.project,),
    ).fetchone()
    assert op[1] == [roles.editor]
    asyncio.run(operations.undo_operation(shared.lib.project, str(op[0])))
    after = client.get(f'{base(shared)}/photos', headers=as_person(roles.viewer)).json()
    assert after['photos'][0]['image_id'] == first


# --- taking photos out: never the trash ----------------------------------------------------------------


def _contribute(shared: Shared, user: int, positions: list[int]) -> None:
    for i in positions:
        shared.sql(
            'INSERT INTO share_contributions (share_key, photo_key, project_id, contributor_user_key) '
            'VALUES (%s, %s, %s, %s)',
            shared.lib.share, shared.key(i), shared.lib.project, user,
        )  # fmt: skip


def _remove(client: TestClient, shared: Shared, user: int, positions: list[int]) -> Any:
    return client.request(
        'DELETE',
        f'{base(shared)}/photos',
        json={'image_ids': shared.ids(positions)},
        headers=as_person(user),
    )


def test_a_viewer_cannot_take_photos_out_a_contributor_only_his_own_and_an_editor_any(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    _contribute(shared, roles.contributor, [1])
    refused = _remove(client, shared, roles.viewer, [1])
    assert (refused.status_code, code_of(refused)) == (403, 'share_role_missing')
    not_mine = _remove(client, shared, roles.contributor, [0, 1])
    assert (not_mine.status_code, code_of(not_mine)) == (422, 'validation_failed')
    still = client.get(base(shared), headers=as_person(roles.viewer)).json()
    assert still['photo_count'] == 6
    own = _remove(client, shared, roles.contributor, [1])
    assert own.status_code == 200
    assert own.json()['photo_count'] == 5
    anyone = _remove(client, shared, roles.editor, [0, 2])
    assert anyone.status_code == 200
    assert anyone.json()['photo_count'] == 3


def test_a_removed_photo_leaves_the_album_but_stays_in_the_library_and_loses_its_credit(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    _contribute(shared, roles.contributor, [1])
    assert _remove(client, shared, roles.contributor, [1]).status_code == 200
    trashed = shared.conn.execute(
        'SELECT trashed_at, hidden FROM photo_state WHERE photo_key = %s', (shared.key(1),)
    ).fetchone()
    assert trashed == (None, False)
    member = shared.conn.execute(
        'SELECT count(*) FROM membership_state WHERE entity_key = %s AND subject_key = %s',
        (shared.lib.album, shared.key(1)),
    ).fetchone()[0]
    assert member == 0
    credit = shared.conn.execute(
        'SELECT count(*) FROM share_contributions WHERE share_key = %s', (shared.lib.share,)
    ).fetchone()[0]
    assert credit == 0


def test_a_photo_the_share_does_not_show_cannot_be_taken_out_and_the_refusal_tells_nothing(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(2))
    hidden = _remove(client, shared, roles.editor, [2])
    outside = _remove(client, shared, roles.editor, [7])
    assert (hidden.status_code, outside.status_code) == (422, 422)
    assert hidden.json() == outside.json()


def test_more_photos_than_the_library_writes_inline_are_refused_and_nothing_is_taken(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    ids = [uuid.uuid4().hex for _ in range(201)]
    refused = client.request(
        'DELETE', f'{base(shared)}/photos', json={'image_ids': ids}, headers=as_person(roles.editor)
    )
    assert (refused.status_code, code_of(refused)) == (422, 'validation_failed')


# --- leaving ------------------------------------------------------------------------------------------


def test_a_person_with_a_direct_grant_leaves_and_then_the_album_is_gone_for_him(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    left = client.delete(f'{base(shared)}/membership', headers=as_person(roles.viewer))
    assert left.status_code == 204
    gone = client.get(base(shared), headers=as_person(roles.viewer))
    assert (gone.status_code, code_of(gone)) == (404, 'share_not_found')
    mine = client.get('/curation/shared', headers=as_person(roles.viewer)).json()
    assert mine['albums'] == []
    assert mine['sentence']
    audit = shared.conn.execute(
        "SELECT count(*) FROM audit_events WHERE kind = 'share_left' AND subject_user_key = %s",
        (roles.viewer,),
    ).fetchone()[0]
    assert audit == 1


def test_a_member_of_a_granted_group_leaves_keeps_the_group_and_can_be_granted_again(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    team = group(shared.conn, shared.lib.owner, 'Cousins')
    kim = person(shared.conn)
    group_member(shared.conn, team, kim)
    shared.sql(
        'INSERT INTO share_grants (project_id, share_key, grantee_group_key, role) '
        'VALUES (%s, %s, %s, %s)',
        shared.lib.project, shared.lib.share, team, VIEWER,
    )  # fmt: skip
    assert client.get(base(shared), headers=as_person(kim)).status_code == 200
    assert client.delete(f'{base(shared)}/membership', headers=as_person(kim)).status_code == 204
    assert client.get(base(shared), headers=as_person(kim)).status_code == 404
    kept = shared.conn.execute(
        'SELECT count(*) FROM user_group_members WHERE group_key = %s AND user_key = %s',
        (team, kim),
    ).fetchone()[0]
    assert kept == 1
    # the group still reaches its other people
    other = person(shared.conn)
    group_member(shared.conn, team, other)
    assert client.get(base(shared), headers=as_person(other)).status_code == 200


# --- nobody but the owner changes the share -------------------------------------------------------------


def _owner_routes(shared: Shared) -> list[tuple[str, str, dict[str, Any] | None]]:
    root = f'/curation/projects/{slug_of(shared)}/library'
    album = f'{root}/albums/{wire_album(shared)}/share'
    some = str(uuid.uuid4())
    return [
        ('GET', f'{root}/shares/choices', None),
        ('GET', album, None),
        ('PUT', album, {'details': 'drop', 'allow_download': False, 'comments_enabled': False}),
        ('POST', f'{album}/grants', {'user_id': some, 'role': 'viewer'}),
        ('PATCH', f'{album}/grants/{some}', {'role': 'editor'}),
        ('DELETE', f'{album}/grants/{some}', None),
        ('DELETE', album, None),
    ]


@pytest.mark.parametrize('who', ['viewer', 'contributor', 'editor', 'stranger'])
def test_no_recipient_reaches_an_owner_route_of_the_share(
    client: TestClient, shared: Shared, roles: Roles, who: str
) -> None:
    user = getattr(roles, who)
    for method, url, body in _owner_routes(shared):
        answer = client.request(method, url, json=body, headers=as_person(user))
        assert (answer.status_code, code_of(answer)) == (404, 'project_not_found'), (method, url)
    count = shared.conn.execute(
        'SELECT count(*) FROM album_shares WHERE share_key = %s', (shared.lib.share,)
    ).fetchone()[0]
    assert count == 1


def test_only_the_owner_stops_sharing_and_every_recipient_then_gets_the_one_404(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    root = f'/curation/projects/{slug_of(shared)}/library/albums/{wire_album(shared)}/share'
    stopped = client.delete(root, headers=as_person(shared.lib.owner))
    assert stopped.status_code == 204
    again = client.delete(root, headers=as_person(shared.lib.owner))
    assert again.status_code == 204
    for user in (roles.viewer, roles.contributor, roles.editor):
        answer = client.get(base(shared), headers=as_person(user))
        assert (answer.status_code, code_of(answer)) == (404, 'share_not_found')
    left = shared.conn.execute(
        'SELECT (SELECT count(*) FROM album_shares WHERE project_id = %(p)s), '
        '(SELECT count(*) FROM share_grants WHERE project_id = %(p)s)',
        {'p': shared.lib.project},
    ).fetchone()
    assert left == (0, 0)
