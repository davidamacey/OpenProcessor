"""The guard, the link principal and the lookups before a share is bound (chapter 15 INTERFACE section 5).

Every cause of "not yours", "not there", "revoked", "wrong library" and "not live in the database" is the same
404 ``share_not_found`` (one body); the one other answer is 410 ``share_expired`` for an expired link under a
valid session. The first half drives ``authenticate`` with no database (the link cookie, the CSRF rule, the
classes); the second half (``-m db``, pending the wave run) drives the guard against a real PostgreSQL as the
application role, with the library registry and the share rule's own read replaced by a probe that binds a
transaction (so the database's own refusal is part of every case).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import secrets
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _accounts_rows import person
from _share_registry import Registry
from _sharing_rows import Library, exit_row, grant, group, group_member, library, partner
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from src.config.projects import ProjectRecord
from src.core import client_ip
from src.core.auth import (
    AccessRules,
    Principal,
    _authorize,
    authenticate,
    install_account_access,
    link_principal,
)
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db.repos.share_directory import LinkRecord, LinkSessionRecord
from src.db.session import async_session_factory, project_tx
from src.domain import share_roles
from src.domain.access import RouteClass
from src.domain.share_roles import VISITOR, ScopeRole
from src.domain.share_words import (
    CONTRIBUTOR,
    EDITOR,
    LINK_COOKIE_PREFIX,
    SESSION_DAYS,
    SESSION_MAX_PER_LINK,
    SHARE_EXPIRED_WORDS,
    SHARE_NOT_FOUND_WORDS,
    SHARE_ROLE_MISSING_WORDS,
    VIEWER,
    link_cookie_name,
)
from src.routers._access import required_scope
from src.services.accounts import AccountRefusalError, credentials as account_credentials
from src.services.library.memories.eligibility import SharedEligibility
from src.services.sharing import credentials, guard, link_sessions
from tests._fake_args import fake_as


NOT_FOUND = (404, {'error': 'share_not_found', 'message': SHARE_NOT_FOUND_WORDS})
LINK_ID = uuid.uuid4()
OTHER_LINK_ID = uuid.uuid4()


def _found(
    link_id: uuid.UUID = LINK_ID, *, state: str = 'open', session_key: int = 7
) -> LinkSessionRecord:
    now = dt.datetime.now(dt.UTC)
    link = LinkRecord(
        link_key=3,
        link_id=link_id,
        project_id=uuid.uuid4(),
        project_slug='lib-slug',
        share_key=None,
        target='photos',
        details='keep',
        allow_download=True,
        allow_upload=False,
        password_hash=None,
        expires_at=now + dt.timedelta(days=1),
        revoked_at=None,
    )
    return LinkSessionRecord(
        session_key, b'\x00' * 32, state, None, now + dt.timedelta(hours=1), link
    )


# --- authenticate and the link cookie: no database ----------------------------------------------------------

_CLASSES: dict[tuple[str, str], RouteClass] = {
    ('GET', '/probe/link/{link_id}'): 'link',
    ('POST', '/probe/link/{link_id}'): 'link',
    ('GET', '/probe/member'): 'member',
}


@pytest.fixture
def statements(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every database statement either credentials module would run is counted (and refused)."""
    seen: list[str] = []

    def refuse(reason: str = '') -> Any:
        seen.append(reason)
        raise AssertionError('a database statement was run: ' + reason)

    monkeypatch.setattr(credentials, '_tx', refuse)
    monkeypatch.setattr(account_credentials, 'credential_tx', refuse)
    monkeypatch.setattr(client_ip._RESOLVED, 'addresses', frozenset())
    monkeypatch.setattr(client_ip, '_resolve', lambda _names: frozenset())
    return seen


@pytest.fixture
def client(statements: list[str], monkeypatch: pytest.MonkeyPatch) -> TestClient:
    app = FastAPI(dependencies=[Depends(authenticate)])
    install_account_access(
        app,
        AccessRules(route_class=lambda m, p: _CLASSES.get((m, p)), required_scope=required_scope),
    )
    app.exception_handler(RequestRejectedError)(request_rejected_response)

    def who(request: Request) -> dict[str, Any]:
        principal: Principal | None = request.state.principal
        return {
            'kind': None if principal is None else principal.kind,
            'session': None if principal is None else principal.link_session_key,
            'project': None if principal is None or principal.link_project_id is None else 'set',
        }

    app.get('/probe/link/{link_id}')(who)
    app.post('/probe/link/{link_id}')(who)
    app.get('/probe/member')(who)

    async def nobody_is_pending() -> bool:
        return False

    monkeypatch.setattr(account_credentials, 'owner_is_pending', nobody_is_pending)
    return TestClient(app, raise_server_exceptions=False)


def _cookie(link_id: uuid.UUID, token: str = 'visitor-token') -> dict[str, str]:
    return {'cookie': f'{link_cookie_name(str(link_id))}={token}'}


def test_a_link_route_with_no_cookie_is_the_one_404_before_any_database_statement(
    client: TestClient, statements: list[str]
) -> None:
    answer = client.get(f'/probe/link/{LINK_ID}')
    assert (answer.status_code, answer.json()['detail']) == NOT_FOUND
    assert statements == []


def test_a_cookie_of_another_link_or_a_session_cookie_alone_is_the_same_404_with_no_lookup(
    client: TestClient, statements: list[str]
) -> None:
    other = client.get(f'/probe/link/{LINK_ID}', headers=_cookie(OTHER_LINK_ID))
    person_only = client.get(f'/probe/link/{LINK_ID}', headers={'cookie': '__Host-op_session=abc'})
    for answer in (other, person_only):
        assert (answer.status_code, answer.json()['detail']) == NOT_FOUND
    assert statements == []


def test_a_malformed_link_id_in_the_path_is_the_same_404(
    client: TestClient, statements: list[str]
) -> None:
    answer = client.get(
        '/probe/link/not-a-uuid', headers={'cookie': f'{LINK_COOKIE_PREFIX}not-a-uuid=x'}
    )
    assert (answer.status_code, answer.json()['detail']) == NOT_FOUND
    assert statements == []


def test_a_cookie_whose_session_is_unknown_or_of_another_link_is_the_same_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    looked_up: list[str] = []

    async def unknown(token: str) -> None:
        looked_up.append(token)

    monkeypatch.setattr(link_sessions, 'read', unknown)
    answer = client.get(f'/probe/link/{LINK_ID}', headers=_cookie(LINK_ID))
    assert (answer.status_code, answer.json()['detail']) == NOT_FOUND
    assert looked_up == ['visitor-token']

    async def of_another_link(_token: str) -> LinkSessionRecord:
        return _found(OTHER_LINK_ID)

    monkeypatch.setattr(link_sessions, 'read', of_another_link)
    answer = client.get(f'/probe/link/{LINK_ID}', headers=_cookie(LINK_ID))
    assert (answer.status_code, answer.json()['detail']) == NOT_FOUND


def test_the_cookie_of_the_paths_link_makes_the_link_principal_and_a_session_cookie_is_ignored(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def found(_token: str) -> LinkSessionRecord:
        return _found(LINK_ID, session_key=42)

    monkeypatch.setattr(link_sessions, 'read', found)
    both = {'cookie': f'{_cookie(LINK_ID)["cookie"]}; __Host-op_session=a-persons-session'}
    answer = client.get(f'/probe/link/{LINK_ID}', headers=both)
    assert answer.json() == {'kind': 'link', 'session': 42, 'project': 'set'}
    principal = link_principal(_found(LINK_ID, session_key=42))
    assert (principal.kind, principal.user_key, principal.scopes) == ('link', None, frozenset())


def test_a_link_cookie_on_a_route_that_is_not_a_link_route_is_ignored(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never(_token: str) -> None:
        raise AssertionError('a link cookie was read on a member route')

    monkeypatch.setattr(link_sessions, 'read', never)
    answer = client.get('/probe/member', headers=_cookie(LINK_ID))
    assert answer.status_code == 401
    assert answer.json()['detail']['error'] == 'not_signed_in'


@pytest.mark.parametrize('site', ['cross-site', 'same-site'])
def test_an_unsafe_link_request_passes_the_cross_site_rule_before_any_lookup(
    client: TestClient, statements: list[str], site: str
) -> None:
    headers = {**_cookie(LINK_ID), 'sec-fetch-site': site}
    answer = client.post(f'/probe/link/{LINK_ID}', headers=headers)
    assert answer.status_code == 403
    assert answer.json()['detail']['error'] == 'csrf_origin_mismatch'
    assert statements == []


def test_an_unsafe_link_request_from_the_same_origin_reaches_the_lookup(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def found(_token: str) -> LinkSessionRecord:
        return _found(LINK_ID)

    monkeypatch.setattr(link_sessions, 'read', found)
    headers = {**_cookie(LINK_ID), 'sec-fetch-site': 'same-origin'}
    assert client.post(f'/probe/link/{LINK_ID}', headers=headers).json()['kind'] == 'link'


def _rules_request() -> Any:
    rules = AccessRules(route_class=lambda *_: 'shared', required_scope=required_scope)
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(access_rules=rules)))


def _key(**fields: Any) -> Principal:
    return Principal(kind='user', user_key=5, **fields)


def test_a_key_limited_to_one_library_reaches_no_shared_route() -> None:
    limited = _key(scopes=frozenset({'library.read'}), project_id=uuid.uuid4())
    with pytest.raises(AccountRefusalError) as caught:
        _authorize(_rules_request(), limited, 'shared', 'GET', '/x')
    assert (caught.value.status, caught.value.code) == (403, 'scope_missing')


def test_a_shared_route_asks_the_library_scope_of_its_method() -> None:
    reader = _key(scopes=frozenset({'library.read'}))
    _authorize(_rules_request(), reader, 'shared', 'GET', '/x')
    with pytest.raises(AccountRefusalError):
        _authorize(_rules_request(), reader, 'shared', 'PUT', '/x')
    _authorize(_rules_request(), _key(scopes=frozenset({'library.write'})), 'shared', 'PUT', '/x')
    with pytest.raises(AccountRefusalError):
        _authorize(
            _rules_request(), _key(scopes=frozenset({'curation.read'})), 'shared', 'GET', '/x'
        )


def test_a_link_route_takes_no_key_scope_and_the_cookie_is_strict() -> None:
    assert required_scope('link', 'GET', '/x') is None
    assert link_cookie_name(str(LINK_ID)) == f'__Host-op_link_{LINK_ID}'


# --- the roles --------------------------------------------------------------------------------------------


def _scope(role: ScopeRole) -> guard.ShareScope:
    return guard.ShareScope(
        project=fake_as(ProjectRecord, SimpleNamespace(id=uuid.uuid4())),
        source=guard.LinkPhotos(1),
        principal_kind='link',
        role=role,
        details='keep',
        allow_download=True,
        allow_upload=False,
        comments_enabled=False,
        recipient_project_id=None,
        rule=SharedEligibility(('TRUE',)),
    )


def test_a_weaker_role_is_refused_and_a_route_with_no_role_is_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roles = {('PUT', '/r/order'): EDITOR, ('GET', '/r/photos'): VIEWER}
    monkeypatch.setattr(share_roles, 'ROUTE_ROLES', roles)
    guard.enforce_route_role(_scope(EDITOR), 'PUT', '/r/order')
    guard.enforce_route_role(_scope(VIEWER), 'GET', '/r/photos')
    with pytest.raises(RequestRejectedError) as weaker:
        guard.enforce_route_role(_scope(CONTRIBUTOR), 'PUT', '/r/order')
    assert weaker.value.status_code == 403
    assert weaker.value.detail['error'] == 'share_role_missing'
    assert weaker.value.detail['message'] == SHARE_ROLE_MISSING_WORDS
    with pytest.raises(RequestRejectedError):
        guard.enforce_route_role(
            _scope(VISITOR), 'GET', '/r/photos'
        )  # a visitor holds no album role
    with pytest.raises(RequestRejectedError) as unlisted:
        guard.enforce_route_role(_scope(EDITOR), 'DELETE', '/r/unlisted')
    assert (unlisted.value.status_code, unlisted.value.detail) == (404, NOT_FOUND[1])


def test_the_guard_and_its_lookups_keep_no_state_between_requests() -> None:
    from pathlib import Path

    for module in (guard, credentials, link_sessions):
        assert module.__file__ is not None
        source = Path(module.__file__).read_text(encoding='utf-8')
        assert 'lru_cache' not in source
        assert '@cache' not in source
        assert 'global ' not in source


def test_a_session_expires_with_its_link_or_in_seven_days_whichever_is_first() -> None:
    now = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
    soon, late = now + dt.timedelta(days=2), now + dt.timedelta(days=30)
    assert link_sessions.session_expiry(soon, now) == soon
    assert link_sessions.session_expiry(late, now) == now + dt.timedelta(days=SESSION_DAYS)
    assert SESSION_MAX_PER_LINK == 500


# --- the guard against a database ---------------------------------------------------------------------------


async def _probe(session: Any, project_id: uuid.UUID) -> SharedEligibility:
    """The share rule's own read is a transaction of the bound share: the database's check is part of it."""
    async with project_tx(session, project_id):
        await session.execute(text('SELECT 1'))
    return SharedEligibility(('TRUE',))


@pytest.fixture
def served(served_real: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard, 'shared_eligibility', _probe)


async def _outcome(binding: Any) -> Any:
    try:
        async with binding as scope:
            return scope
    except RequestRejectedError as exc:
        return exc.status_code, exc.detail


def _album(share_id: Any, user: int | None, method: str = 'GET') -> Any:
    return guard.album_binding(str(share_id), user_key=user, method=method)


def _share_id(conn: Any, lib: Library) -> uuid.UUID:
    return conn.execute(
        'SELECT share_id FROM album_shares WHERE share_key = %s', (lib.share,)
    ).fetchone()[0]


def _set_library(conn: Any, lib: Library, status: str) -> None:
    pre = ", pre_delete_status = 'active'" if status == 'deleting' else ''
    conn.execute(f'UPDATE projects SET status = %s{pre} WHERE id = %s', (status, lib.project))


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_album_shared_with_a_person_is_served_with_their_role_and_their_own_library(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-album')
    alice = person(super_conn)
    mine = library(super_conn, 'guard-alice-lib', owner=alice)
    super_conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (mine.project,))
    grant(super_conn, lib, user=alice, role=CONTRIBUTOR)
    scope = await _outcome(_album(_share_id(super_conn, lib), alice))
    assert isinstance(scope, guard.ShareScope)
    assert (scope.role, scope.principal_kind, scope.details) == (CONTRIBUTOR, 'user', 'keep')
    assert scope.source == guard.AlbumSource(lib.share, lib.album)
    assert scope.project_id == lib.project
    assert scope.recipient_project_id == mine.project
    assert scope.rule == SharedEligibility(('TRUE',))
    assert (scope.allow_upload, scope.comments_enabled) == (False, True)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_with_only_a_group_grant_gets_the_group_s_role(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-group')
    alice = person(super_conn)
    team = group(super_conn, lib.owner)
    group_member(super_conn, team, alice)
    grant(super_conn, lib, group_key=team, role=EDITOR)
    scope = await _outcome(_album(_share_id(super_conn, lib), alice))
    assert scope.role == EDITOR
    assert scope.recipient_project_id is None  # nobody owns a library of their own here


@pytest.mark.db
@pytest.mark.asyncio
async def test_every_cause_of_not_yours_is_the_same_404_body_for_an_album(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-album-no')
    sid = _share_id(super_conn, lib)
    stranger = person(super_conn)
    left = person(super_conn)
    removed = person(super_conn)
    disabled = person(super_conn)
    team = group(super_conn, lib.owner)
    for who in (left, removed):
        group_member(super_conn, team, who)
    grant(super_conn, lib, group_key=team)
    exit_row(super_conn, lib, left)
    super_conn.execute(
        'DELETE FROM user_group_members WHERE group_key = %s AND user_key = %s', (team, removed)
    )
    grant(super_conn, lib, user=disabled)
    super_conn.execute("UPDATE users SET state = 'disabled' WHERE user_key = %s", (disabled,))
    answers = {
        'unknown share': await _outcome(_album(uuid.uuid4(), stranger)),
        'malformed id': await _outcome(_album('not-an-id', stranger)),
        'no grant': await _outcome(_album(sid, stranger)),
        'person who left': await _outcome(_album(sid, left)),
        'group member removed': await _outcome(_album(sid, removed)),
        'disabled person': await _outcome(_album(sid, disabled)),
        'no person at all': await _outcome(_album(sid, None)),
    }
    assert answers == dict.fromkeys(answers, NOT_FOUND)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_disabled_owner_or_a_library_being_deleted_stops_an_album(
    served: None, super_conn: Any
) -> None:
    lib, gone = library(super_conn, 'guard-owner'), library(super_conn, 'guard-gone')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice)
    grant(super_conn, gone, user=alice)
    assert isinstance(await _outcome(_album(_share_id(super_conn, lib), alice)), guard.ShareScope)
    super_conn.execute("UPDATE users SET state = 'disabled' WHERE user_key = %s", (lib.owner,))
    _set_library(super_conn, gone, 'deleting')
    assert await _outcome(_album(_share_id(super_conn, lib), alice)) == NOT_FOUND
    assert await _outcome(_album(_share_id(super_conn, gone), alice)) == NOT_FOUND
    for status in ('building', 'failed'):
        again = library(super_conn, f'guard-{status}')
        grant(super_conn, again, user=alice)
        _set_library(super_conn, again, status)
        assert await _outcome(_album(_share_id(super_conn, again), alice)) == NOT_FOUND


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_archived_library_is_read_but_never_written_through_a_share(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-archived')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice, role=CONTRIBUTOR)
    _set_library(super_conn, lib, 'archived')
    sid = _share_id(super_conn, lib)
    assert isinstance(await _outcome(_album(sid, alice)), guard.ShareScope)
    refused = await _outcome(_album(sid, alice, 'PUT'))
    assert refused[0] == 409
    assert refused[1]['error'] == 'project_read_only'


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_share_of_a_library_is_never_served_as_another_library(
    served: None, super_conn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib, other = library(super_conn, 'guard-mine'), library(super_conn, 'guard-other')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice)
    truthful = Registry()
    other_slug = super_conn.execute(
        'SELECT slug FROM projects WHERE id = %s', (other.project,)
    ).fetchone()[0]

    class WrongRegistry:
        stale = False

        async def lookup(self, _slug: str) -> Any:
            return await truthful.lookup(other_slug)  # answers another library's record

    monkeypatch.setattr(guard, 'get_project_registry', WrongRegistry)
    assert await _outcome(_album(_share_id(super_conn, lib), alice)) == NOT_FOUND


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_real_share_rule_is_read_under_each_kind_of_share(
    served_real: None, super_conn: Any
) -> None:
    from src.services.library.memories.eligibility import DATED, PHOTO_ONLY

    lib = library(super_conn, 'guard-real')
    alice, friend = person(super_conn), person(super_conn)
    grant(super_conn, lib, user=alice)
    partner_key = partner(super_conn, lib, friend)
    link_id, _token, found = await _visit(super_conn, lib)
    scopes = [
        await _outcome(_album(_share_id(super_conn, lib), alice)),
        await _outcome(_link(link_id, found)),
        await _outcome(
            guard.partner_binding(
                str(_partner_id(super_conn, partner_key)), user_key=friend, method='GET'
            )
        ),
    ]
    for scope in scopes:
        assert isinstance(scope, guard.ShareScope), scope
        assert PHOTO_ONLY in scope.rule.where_shared
        assert DATED not in scope.rule.where_shared


# --- partner ---------------------------------------------------------------------------------------------


def _partner_id(conn: Any, key: int) -> uuid.UUID:
    return conn.execute(
        'SELECT partner_id FROM partner_shares WHERE partner_key = %s', (key,)
    ).fetchone()[0]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_partner_is_served_and_nobody_else_is(served: None, super_conn: Any) -> None:
    lib = library(super_conn, 'guard-partner')
    friend, stranger, owner = person(super_conn), person(super_conn), lib.owner
    key = partner(super_conn, lib, friend)
    pid = _partner_id(super_conn, key)
    scope = await _outcome(guard.partner_binding(str(pid), user_key=friend, method='GET'))
    assert isinstance(scope, guard.ShareScope)
    assert (scope.role, scope.source) == ('partner', guard.PartnerLibrary(key))
    assert (scope.recipient_project_id, scope.comments_enabled, scope.allow_upload) == (
        None,
        False,
        False,
    )
    answers = [
        await _outcome(guard.partner_binding(str(uuid.uuid4()), user_key=friend, method='GET')),
        await _outcome(guard.partner_binding(str(pid), user_key=stranger, method='GET')),
        await _outcome(guard.partner_binding(str(pid), user_key=owner, method='GET')),
        await _outcome(guard.partner_binding(str(pid), user_key=None, method='GET')),
        await _outcome(guard.partner_binding('x', user_key=friend, method='GET')),
    ]
    assert answers == [NOT_FOUND] * 5
    super_conn.execute("UPDATE users SET state = 'disabled' WHERE user_key = %s", (lib.owner,))
    assert (
        await _outcome(guard.partner_binding(str(pid), user_key=friend, method='GET')) == NOT_FOUND
    )


# --- links ---------------------------------------------------------------------------------------------


def _link_row(
    conn: Any, lib: Library, key: str, *, album: bool = False, slug: str | None = None
) -> uuid.UUID:
    return conn.execute(
        'INSERT INTO share_links (project_id, share_key, target, key_hash, slug, password_hash, '
        'expires_at, details, allow_download) SELECT %s, %s, %s, '
        "CASE WHEN %s::text IS NULL THEN sha256(convert_to(%s, 'UTF8')) END, %s, "
        "CASE WHEN %s::text IS NULL THEN NULL ELSE 'hash' END, now() + interval '7 days', 'keep', true "
        'RETURNING link_id',
        (
            lib.project,
            lib.share if album else None,
            'album' if album else 'photos',
            slug,
            key,
            slug,
            slug,
        ),
    ).fetchone()[0]


async def _visit(
    conn: Any, lib: Library, *, album: bool = False, needs_password: bool = False
) -> tuple[uuid.UUID, str, LinkSessionRecord]:
    """A link with a key, a session the way ``link_sessions`` makes it, and the record ``authenticate`` reads."""
    key = secrets.token_urlsafe(32)
    link_id = _link_row(conn, lib, key, album=album)
    record = await credentials.link_by_key(key)
    assert record is not None
    issued = await link_sessions.issue(record, needs_password=needs_password)
    assert issued is not None
    found = await link_sessions.read(issued.token)
    assert found is not None
    return link_id, issued.token, found


def _link(link_id: uuid.UUID | str, found: LinkSessionRecord | None, method: str = 'GET') -> Any:
    return guard.link_binding(str(link_id), found, method=method)


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_open_link_session_is_served_as_a_visitor_with_the_links_settings(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-link')
    photos_id, _t, photos = await _visit(super_conn, lib)
    album_id, _t2, album = await _visit(super_conn, lib, album=True)
    one = await _outcome(_link(photos_id, photos))
    two = await _outcome(_link(album_id, album))
    assert (one.role, one.principal_kind, one.recipient_project_id) == (VISITOR, 'link', None)
    assert one.source == guard.LinkPhotos(photos.link.link_key)
    assert two.source == guard.LinkAlbum(album.link.link_key, lib.share)
    assert (one.details, one.allow_download, one.allow_upload, one.comments_enabled) == (
        'keep',
        True,
        False,
        False,
    )


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_link_and_an_album_share_carry_their_plate_text_switch_into_the_scope(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-plate-switch')
    link_id, _token, found = await _visit(super_conn, lib)
    off = await _outcome(_link(link_id, found))
    assert off.include_plate_text is False
    super_conn.execute(
        'UPDATE share_links SET include_plate_text = true WHERE link_key = %s',
        (found.link.link_key,),
    )
    refreshed = await link_sessions.read(_token)
    on = await _outcome(_link(link_id, refreshed))
    assert on.include_plate_text is True
    friend = person(super_conn)
    grant(super_conn, lib, user=friend)
    share_id = _share_id(super_conn, lib)
    assert (await _outcome(_album(share_id, friend))).include_plate_text is False
    super_conn.execute(
        'UPDATE album_shares SET include_plate_text = true WHERE share_key = %s', (lib.share,)
    )
    assert (await _outcome(_album(share_id, friend))).include_plate_text is True


@pytest.mark.db
@pytest.mark.asyncio
async def test_every_cause_of_not_yours_is_the_same_404_body_for_a_link(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-link-no')
    link_id, _token, found = await _visit(super_conn, lib)
    other_id, _t, other_found = await _visit(super_conn, lib)
    gate_id, _t2, gate = await _visit(super_conn, lib, needs_password=True)
    old_id, _t3, old = await _visit(super_conn, lib)
    super_conn.execute(
        "UPDATE share_link_sessions SET expires_at = now() - interval '1 minute' WHERE session_key = %s",
        (old.session_key,),
    )
    old = await link_sessions.read(_t3) or old
    revoked_id, _t4, revoked = await _visit(super_conn, lib)
    super_conn.execute(
        'UPDATE share_links SET revoked_at = now() WHERE link_key = %s', (revoked.link.link_key,)
    )
    revoked = await link_sessions.read(_t4) or revoked
    answers = {
        'no session': await _outcome(_link(link_id, None)),
        'a session of another link': await _outcome(_link(link_id, other_found)),
        'a session at the gate': await _outcome(_link(gate_id, gate)),
        'an expired session': await _outcome(_link(old_id, old)),
        'a revoked link': await _outcome(_link(revoked_id, revoked)),
        'a malformed id': await _outcome(_link('nope', found)),
    }
    assert answers == dict.fromkeys(answers, NOT_FOUND)
    assert isinstance(await _outcome(_link(other_id, other_found)), guard.ShareScope)


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_expired_link_under_a_valid_session_is_410_and_a_revoked_one_is_404_even_when_expired(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-link-expired')
    link_id, token, found = await _visit(super_conn, lib)
    super_conn.execute(
        "UPDATE share_links SET expires_at = now() - interval '1 minute' WHERE link_key = %s",
        (found.link.link_key,),
    )
    expired = await link_sessions.read(token)
    assert await _outcome(_link(link_id, expired)) == (
        410,
        {'error': 'share_expired', 'message': SHARE_EXPIRED_WORDS},
    )
    super_conn.execute(
        'UPDATE share_links SET revoked_at = now() WHERE link_key = %s', (found.link.link_key,)
    )
    assert await _outcome(_link(link_id, await link_sessions.read(token))) == NOT_FOUND


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_link_stops_at_once_when_its_owner_is_disabled_or_its_library_is_deleted(
    served: None, super_conn: Any
) -> None:
    lib, gone = library(super_conn, 'guard-link-owner'), library(super_conn, 'guard-link-gone')
    first_id, _t, first = await _visit(super_conn, lib)
    second_id, _t2, second = await _visit(super_conn, gone)
    assert isinstance(await _outcome(_link(first_id, first)), guard.ShareScope)
    super_conn.execute("UPDATE users SET state = 'deleting' WHERE user_key = %s", (lib.owner,))
    _set_library(super_conn, gone, 'deleting')
    # the owner's state is the database's to refuse (Python reads no user): the one 404 comes from share_not_live
    assert await _outcome(_link(first_id, first)) == NOT_FOUND
    assert await _outcome(_link(second_id, second)) == NOT_FOUND


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_revoke_is_seen_by_the_next_request_with_no_cache_and_by_a_transaction_already_running(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-link-revoke')
    link_id, token, found = await _visit(super_conn, lib)
    assert isinstance(await _outcome(_link(link_id, found)), guard.ShareScope)  # a first request
    super_conn.execute(
        'DELETE FROM share_link_sessions WHERE session_key = %s', (found.session_key,)
    )
    assert (
        await link_sessions.read(token) is None
    )  # a second request's lookup, another process would see it too
    assert (
        await _outcome(_link(link_id, found)) == NOT_FOUND
    )  # even a stale record is refused by the database


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_revoke_during_a_request_is_refused_by_its_next_transaction(
    served: None, super_conn: Any
) -> None:
    from src.db.session import is_share_not_live

    lib = library(super_conn, 'guard-link-during')
    link_id, _token, found = await _visit(super_conn, lib)
    async with _link(link_id, found) as scope:
        super_conn.execute(
            'UPDATE share_links SET revoked_at = now() WHERE link_key = %s', (found.link.link_key,)
        )
        with pytest.raises(DBAPIError) as caught:
            async with async_session_factory()() as session, project_tx(session, scope.project_id):
                await session.execute(text('SELECT 1'))
    assert is_share_not_live(caught.value)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_visitor_write_to_an_archived_library_is_the_one_404(
    served: None, super_conn: Any
) -> None:
    lib = library(super_conn, 'guard-link-archived')
    link_id, _token, found = await _visit(super_conn, lib)
    _set_library(super_conn, lib, 'archived')
    assert isinstance(await _outcome(_link(link_id, found)), guard.ShareScope)
    assert await _outcome(_link(link_id, found, 'POST')) == NOT_FOUND


# --- the lookups and the visitor session --------------------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_link_is_found_by_its_key_or_its_address_and_nothing_else(
    super_conn: Any, bound_async_engine: Any
) -> None:
    lib = library(super_conn, 'cred-link')
    key = secrets.token_urlsafe(32)
    by_key = _link_row(super_conn, lib, key)
    by_slug = _link_row(super_conn, lib, '', slug=f'grandma-{uuid.uuid4().hex[:8]}')
    slug = super_conn.execute(
        'SELECT slug FROM share_links WHERE link_id = %s', (by_slug,)
    ).fetchone()[0]
    found = await credentials.link_by_key(key)
    assert found is not None
    assert found.link_id == by_key
    assert found.project_id == lib.project
    by_slug_record = await credentials.link_by_slug(slug)
    assert by_slug_record is not None
    assert by_slug_record.link_id == by_slug
    assert await credentials.link_by_key(secrets.token_urlsafe(32)) is None
    assert await credentials.link_by_key('') is None
    assert (
        await credentials.link_by_key('k' * 100_000) is None
    )  # too long to be a key: never hashed
    assert await credentials.link_by_slug(slug.upper()) is None
    assert await credentials.link_by_key(slug) is None  # an address is no key


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_visitor_token_is_stored_only_as_its_hash_and_found_by_it(
    super_conn: Any, bound_async_engine: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    lib = library(super_conn, 'cred-session')
    key = secrets.token_urlsafe(32)
    _link_row(super_conn, lib, key)
    record = await credentials.link_by_key(key)
    assert record is not None
    issued = await link_sessions.issue(record, needs_password=False)
    assert issued is not None
    stored = super_conn.execute(
        'SELECT token_hash, state FROM share_link_sessions WHERE session_key = %s',
        (issued.session_key,),
    ).fetchone()
    assert bytes(stored[0]) == hashlib.sha256(issued.token.encode()).digest()
    assert stored[1] == 'open'
    assert issued.token not in repr(stored)
    found = await link_sessions.read(issued.token)
    assert found is not None
    assert found.session_key == issued.session_key
    assert await link_sessions.read(issued.token + 'x') is None
    assert await link_sessions.read('') is None
    for text_ in (issued.token, key):
        assert all(text_ not in r.getMessage() for r in caplog.records)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_session_is_gate_while_a_password_is_asked_and_lives_no_longer_than_its_link(
    super_conn: Any, bound_async_engine: Any
) -> None:
    lib = library(super_conn, 'cred-expiry')
    key = secrets.token_urlsafe(32)
    _link_row(super_conn, lib, key)
    super_conn.execute("UPDATE share_links SET expires_at = now() + interval '2 days'")
    record = await credentials.link_by_key(key)
    assert record is not None
    issued = await link_sessions.issue(record, needs_password=True)
    assert issued is not None
    state, expires = super_conn.execute(
        'SELECT state, expires_at FROM share_link_sessions WHERE session_key = %s',
        (issued.session_key,),
    ).fetchone()
    assert state == 'gate'
    assert expires == record.expires_at  # the link ends before seven days do


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_link_keeps_the_newest_sessions_and_no_session_is_made_for_a_revoked_link(
    super_conn: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(link_sessions, 'SESSION_MAX_PER_LINK', 3)
    lib = library(super_conn, 'cred-cap')
    key = secrets.token_urlsafe(32)
    _link_row(super_conn, lib, key)
    record = await credentials.link_by_key(key)
    assert record is not None
    tokens = []
    for _ in range(5):
        issued = await link_sessions.issue(record, needs_password=False)
        assert issued is not None
        tokens.append(issued.token)
    alive = [await link_sessions.read(t) for t in tokens]
    assert [a is not None for a in alive] == [False, False, True, True, True]
    assert await link_sessions.end_all(record.link_key) == 3
    assert await link_sessions.read(tokens[-1]) is None
    super_conn.execute(
        'UPDATE share_links SET revoked_at = now() WHERE link_key = %s', (record.link_key,)
    )
    assert await link_sessions.issue(record, needs_password=False) is None


@pytest.mark.db
@pytest.mark.asyncio
async def test_shares_of_a_person_are_the_direct_and_group_grants_less_every_exclusion(
    super_conn: Any, bound_async_engine: Any
) -> None:
    alice = person(super_conn)
    libs = [library(super_conn, f'cred-mine-{i}') for i in range(4)]
    team = group(super_conn, libs[0].owner)
    group_member(super_conn, team, alice)
    grant(super_conn, libs[0], user=alice, role=VIEWER)
    grant(super_conn, libs[1], group_key=team, role=EDITOR)
    grant(super_conn, libs[2], group_key=team, role=EDITOR)
    exit_row(super_conn, libs[2], alice)  # left that album
    grant(super_conn, libs[3], user=alice)
    super_conn.execute("UPDATE users SET state = 'disabled' WHERE user_key = %s", (libs[3].owner,))
    stranger_album = library(super_conn, 'cred-not-mine')
    found = await credentials.shares_of_person(alice)
    assert [(s.share.share_key, s.role) for s in found] == [
        (libs[1].share, EDITOR),
        (libs[0].share, VIEWER),
    ]
    assert stranger_album.share not in [s.share.share_key for s in found]
    assert all(s.share.project_slug for s in found)
    first = await credentials.shares_of_person(alice, limit=1)
    after = await credentials.shares_of_person(alice, after=first[0].share.share_key, limit=1)
    assert [s.share.share_key for s in first + after] == [libs[1].share, libs[0].share]
    assert await credentials.shares_of_person(alice, after=libs[0].share) == []
    assert await credentials.shares_of_person(person(super_conn)) == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_album_and_a_partner_share_are_found_by_wire_id_and_a_role_by_the_one_rule(
    super_conn: Any, bound_async_engine: Any
) -> None:
    lib = library(super_conn, 'cred-ids')
    alice, friend = person(super_conn), person(super_conn)
    grant(super_conn, lib, user=alice, role=CONTRIBUTOR)
    key = partner(super_conn, lib, friend)
    found = await credentials.album_share(_share_id(super_conn, lib))
    assert found is not None
    assert (found.share_key, found.project_id, found.album_entity_key) == (
        lib.share,
        lib.project,
        lib.album,
    )
    assert await credentials.album_share(uuid.uuid4()) is None
    shared = await credentials.partner_share(_partner_id(super_conn, key))
    assert shared is not None
    assert (shared.partner_key, shared.partner_user_key, shared.owner_user_key) == (
        key,
        friend,
        lib.owner,
    )
    assert await credentials.partner_share(uuid.uuid4()) is None
    assert await credentials.role_of(lib.share, alice) == CONTRIBUTOR
    assert await credentials.role_of(lib.share, friend) is None
    mine = library(super_conn, 'cred-own', owner=alice)
    super_conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (mine.project,))
    assert await credentials.own_library(alice) == mine.project
    assert await credentials.own_library(friend) is None
