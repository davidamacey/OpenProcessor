"""Deleting a person: the grace, the cancel and the daily tick (``src.services.accounts.deletion``)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from _admin_fakes import AdminWorld, install_admin
from _client import HEADERS, cookie_header, set_cookies
from _world import PASSWORD, World

from src.core.exceptions import RequestRejectedError
from src.db.repos.account_usage import ProjectRef
from src.domain.access import DELETE_GRACE
from src.domain.account_words import DELETE_BLOCKED
from src.services.accounts import AccountRefusalError, audit, deletion
from src.services.periodic import accounts as accounts_tick
from src.services.projects import delete as project_delete
from src.services.training import model_registry


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth


@pytest.fixture
def extra(world: World, monkeypatch: pytest.MonkeyPatch) -> AdminWorld:
    return install_admin(world, monkeypatch)


def _sign_in(client: TestClient, email: str | None) -> dict[str, str]:
    answer = client.post(
        '/curation/auth/login', json={'email': email, 'password': PASSWORD}, headers=HEADERS
    )
    assert answer.status_code == 200, answer.text
    return {**HEADERS, **cookie_header(set_cookies(answer)[0].split(';')[0].split('=', 1)[1])}


def _admin(client: TestClient, world: World) -> dict[str, str]:
    return _sign_in(client, world.add_user(role='admin').email)


def _error(answer: Any) -> str:
    return str(answer.json()['detail']['error'])


def _deleting(world: World, extra: AdminWorld, *, due_in: dt.timedelta) -> Any:
    person = world.add_user(state='deleting')
    extra.delete_after[person.user_key] = dt.datetime.now(dt.UTC) + due_in
    return person


def test_a_delete_that_waits_on_a_library_says_which_one(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    """After the grace the tick asks each library's delete; the guard refuses one whose model is shared
    with another library. The admin view names it, so the person is not just 'being deleted' forever."""
    headers = _admin(client, world)
    ben = _deleting(world, extra, due_in=-dt.timedelta(days=2))
    extra.waiting[ben.user_key] = ['Holiday 2025', 'Cars']
    body = client.get(f'/curation/admin/users/{ben.id}', headers=headers).json()
    assert body['blocked_reason'] == DELETE_BLOCKED.format(libraries='Holiday 2025, Cars')
    assert 'Holiday 2025' in body['blocked_reason']
    assert 'shares' in body['blocked_reason']


def test_no_blocked_reason_while_the_grace_runs_or_when_nothing_waits(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    headers = _admin(client, world)
    grace = _deleting(world, extra, due_in=dt.timedelta(days=3))
    extra.waiting[grace.user_key] = ['Holiday 2025']
    clear = _deleting(world, extra, due_in=-dt.timedelta(days=2))
    active = world.add_user()
    extra.waiting[active.user_key] = ['Cars']
    for person in (grace, clear, active):
        body = client.get(f'/curation/admin/users/{person.id}', headers=headers).json()
        assert body['blocked_reason'] is None


# --- the grace and the cancel --------------------------------------------------------------


def test_scheduling_ends_sessions_and_keys_at_once_and_names_the_day(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    headers = _admin(client, world)
    ben = world.add_user()
    ben_headers = _sign_in(client, ben.email)
    answer = client.delete(f'/curation/admin/users/{ben.id}', headers=headers)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body['state'], body['state_label']) == ('deleting', 'Being deleted')
    due = dt.datetime.fromisoformat(body['delete_after'].replace('Z', '+00:00'))
    assert abs((due - dt.datetime.now(dt.UTC) - DELETE_GRACE).total_seconds()) < 60
    assert client.get('/curation/account', headers=ben_headers).status_code == 401
    assert [
        r.get('revoked_reason') for r in world.sessions.values() if r['user_key'] == ben.user_key
    ] == ['user_deleted']
    assert extra.keys_revoked == [ben.user_key]
    assert world.audit[-1]['kind'] == 'user_delete_scheduled'
    assert world.audit[-1]['subject_user_key'] == ben.user_key
    assert world.users[ben.user_key].email == ben.email
    again = client.delete(f'/curation/admin/users/{ben.id}', headers=headers)
    assert again.status_code == 200
    assert world.kinds().count('user_delete_scheduled') == 1


@pytest.mark.parametrize(
    ('method', 'path'),
    [
        ('GET', '/curation/account'),
        ('GET', '/curation/account/groups'),
        ('POST', '/curation/account/groups'),
        ('GET', '/curation/account/people'),
        ('GET', '/curation/account/notifications'),
        ('PUT', '/curation/account/notifications'),
        ('GET', '/curation/shared'),
        ('GET', '/curation/shared/partners'),
    ],
)
def test_a_session_that_outlives_the_scheduling_is_refused_on_every_route_by_the_one_dependency(
    client: TestClient, world: World, extra: AdminWorld, method: str, path: str
) -> None:
    """P15-9: sessions end when the deletion is scheduled, and the one auth dependency also refuses a
    session whose person is no longer ``active`` (one that was open in a race, or restored from a backup),
    so no route has to check the state itself."""
    ben = world.add_user()
    ben_headers = _sign_in(client, ben.email)
    world.users[ben.user_key] = replace(world.users[ben.user_key], state='deleting')
    answer = client.request(method, path, headers=ben_headers, json={})
    assert (answer.status_code, _error(answer)) == (401, 'session_expired')


def test_a_person_being_deleted_cannot_sign_in_and_the_owner_cannot_be_scheduled(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    headers = _admin(client, world)
    ben = world.add_user()
    client.delete(f'/curation/admin/users/{ben.id}', headers=headers)
    login = client.post(
        '/curation/auth/login', json={'email': ben.email, 'password': PASSWORD}, headers=HEADERS
    )
    assert login.status_code == 401
    owner = world.add_user(is_owner=True, role='admin')
    denied = client.delete(f'/curation/admin/users/{owner.id}', headers=headers)
    assert (denied.status_code, _error(denied)) == (409, 'owner_protected')
    assert world.users[owner.user_key].state == 'active'
    gone = world.add_user(state='deleted', email=None, password_hash=None)
    refused = client.delete(f'/curation/admin/users/{gone.id}', headers=headers)
    assert (refused.status_code, _error(refused)) == (409, 'user_not_active')
    missing = client.delete(f'/curation/admin/users/{uuid.uuid4()}', headers=headers)
    assert missing.status_code == 404


def test_scheduling_and_restoring_need_step_up(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    headers = _admin(client, world)
    ben = world.add_user()
    for row in world.sessions.values():
        row['reauth_at'] = dt.datetime.now(dt.UTC) - dt.timedelta(hours=1)
    for call in (
        client.delete(f'/curation/admin/users/{ben.id}', headers=headers),
        client.post(f'/curation/admin/users/{ben.id}/restore', headers=headers),
    ):
        assert (call.status_code, _error(call)) == (403, 'reauth_required')
    assert world.users[ben.user_key].state == 'active'


def test_restoring_goes_back_to_where_the_person_was(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    headers = _admin(client, world)
    active = world.add_user()
    off = world.add_user(state='disabled')
    extra.disabled_at[off.user_key] = dt.datetime.now(dt.UTC)
    waiting = world.add_user(state='pending', password_hash=None)
    for person, back in ((active, 'active'), (off, 'disabled'), (waiting, 'pending')):
        client.delete(f'/curation/admin/users/{person.id}', headers=headers)
        done = client.post(f'/curation/admin/users/{person.id}/restore', headers=headers)
        assert done.status_code == 200, done.text
        assert (done.json()['state'], done.json()['delete_after']) == (back, None)
        assert world.audit[-1]['kind'] == 'user_delete_cancelled'
        assert world.audit[-1]['detail'] == {'state': back}
    not_deleting = client.post(f'/curation/admin/users/{active.id}/restore', headers=headers)
    assert (not_deleting.status_code, _error(not_deleting)) == (409, 'user_not_active')


def test_a_deletion_whose_days_are_over_can_no_longer_be_cancelled(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    headers = _admin(client, world)
    over = _deleting(world, extra, due_in=-dt.timedelta(minutes=1))
    open_still = _deleting(world, extra, due_in=dt.timedelta(days=1))
    served = {
        p.id: client.get(f'/curation/admin/users/{p.id}', headers=headers).json()
        for p in (over, open_still)
    }
    assert served[over.id]['delete_cancellable'] is False
    assert served[open_still.id]['delete_cancellable'] is True
    refused = client.post(f'/curation/admin/users/{over.id}/restore', headers=headers)
    assert (refused.status_code, _error(refused)) == (409, 'delete_grace_over')
    assert world.users[over.user_key].state == 'deleting'
    assert 'user_delete_cancelled' not in world.kinds()


def test_a_library_being_deleted_on_its_own_does_not_stop_a_cancel_inside_the_days(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    """The tick starts no delete before the day: a library ``deleting`` then is someone's own act,
    and refusing the cancel would cost the person every other library."""
    headers = _admin(client, world)
    ben = _deleting(world, extra, due_in=dt.timedelta(days=6))
    extra.refs[ben.user_key] = [
        ProjectRef(uuid.uuid4(), 'holiday', 'deleting'),
        ProjectRef(uuid.uuid4(), 'work', 'active'),
    ]
    cancelled = client.post(f'/curation/admin/users/{ben.id}/restore', headers=headers)
    assert cancelled.status_code == 200, cancelled.text
    assert world.users[ben.user_key].state != 'deleting'


# --- the tick ------------------------------------------------------------------------------


class _Projects:
    """The project delete job: what it was asked and what it answers."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.refuse: set[str] = set()
        self.started: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def delete_project(*, slug: str, confirm: str | None, force: bool = False) -> None:
            assert confirm == slug
            if slug in self.refuse:
                raise RequestRejectedError(409, {'error': 'in_use', 'message': 'shared model'})
            self.asked.append(slug)

        async def start_project_delete(_db: object, slug: str) -> None:
            self.started.append(slug)

        class Factory:
            def __call__(self) -> Any:
                return self

            async def __aenter__(self) -> object:
                return object()

            async def __aexit__(self, *_exc: object) -> None:
                return None

        @asynccontextmanager
        async def held(_cls: int, _obj: int = 0) -> AsyncIterator[bool]:
            yield True

        async def stop_shares_among(_session: object, _project_ids: set[uuid.UUID]) -> None:
            return None

        monkeypatch.setattr(project_delete, 'delete_project', delete_project)
        monkeypatch.setattr(project_delete, 'start_project_delete', start_project_delete)
        monkeypatch.setattr(model_registry, 'stop_shares_among', stop_shares_among)
        monkeypatch.setattr(deletion, 'async_session_factory', lambda: Factory())
        monkeypatch.setattr(accounts_tick, 'tick_lock', held)


def _due(world: World, extra: AdminWorld, **changes: Any) -> int:
    person = world.add_user(state='deleting', **changes)
    extra.delete_after[person.user_key] = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=1)
    return person.user_key


@pytest.mark.asyncio
async def test_the_tick_leaves_a_person_alone_until_their_grace_has_ended(
    world: World, extra: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = _Projects()
    projects.install(monkeypatch)
    waiting = world.add_user(state='deleting')
    extra.delete_after[waiting.user_key] = dt.datetime.now(dt.UTC) + dt.timedelta(days=1)
    extra.refs[waiting.user_key] = [ProjectRef(uuid.uuid4(), 'holiday', 'active')]
    report = await accounts_tick.tick()
    assert (report.started, report.tombstoned) == ({}, [])
    assert projects.asked == []
    assert world.users[waiting.user_key].state == 'deleting'


@pytest.mark.asyncio
async def test_the_tick_starts_a_delete_for_each_library_and_keeps_the_row_until_they_are_gone(
    world: World, extra: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = _Projects()
    projects.install(monkeypatch)
    key = _due(world, extra)
    extra.refs[key] = [
        ProjectRef(uuid.uuid4(), 'holiday', 'active'),
        ProjectRef(uuid.uuid4(), 'work', 'archived'),
    ]
    first = await accounts_tick.tick()
    assert projects.asked == ['holiday', 'work']
    assert projects.started == ['holiday', 'work']
    assert first.tombstoned == []
    assert world.users[key].state == 'deleting'
    assert world.users[key].email is not None
    extra.refs[key] = []
    second = await accounts_tick.tick()
    assert second.tombstoned == [world.users[key].id]
    assert projects.asked == ['holiday', 'work']


@pytest.mark.asyncio
async def test_a_library_that_is_still_building_is_waited_for_not_deleted(
    world: World, extra: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = _Projects()
    projects.install(monkeypatch)
    key = _due(world, extra)
    extra.refs[key] = [ProjectRef(uuid.uuid4(), 'new', 'building')]
    report = await accounts_tick.tick()
    assert projects.asked == []
    assert report.tombstoned == []
    assert world.users[key].state == 'deleting'


@pytest.mark.asyncio
async def test_a_library_the_delete_refuses_is_named_and_the_person_waits(
    world: World, extra: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = _Projects()
    projects.install(monkeypatch)
    projects.refuse.add('shared')
    key = _due(world, extra)
    extra.refs[key] = [
        ProjectRef(uuid.uuid4(), 'shared', 'active'),
        ProjectRef(uuid.uuid4(), 'plain', 'active'),
    ]
    report = await accounts_tick.tick()
    assert report.blocked == {world.users[key].id: ['shared']}
    assert projects.asked == ['plain']
    assert world.users[key].state == 'deleting'
    assert report.tombstoned == []


@pytest.mark.asyncio
async def test_a_person_with_no_library_becomes_a_tombstone_that_keeps_the_row(
    world: World, extra: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = _Projects()
    projects.install(monkeypatch)
    key = _due(world, extra, display_name='Ben', pin_hash='x')
    world.passkeys[key] = 1
    extra.oidc[key] = ('https://idp.example.test', 'abc')
    report = await accounts_tick.tick()
    assert report.tombstoned == [world.users[key].id]
    gone = world.users[key]
    assert (gone.state, gone.email, gone.display_name) == ('deleted', None, '')
    assert (gone.password_hash, gone.pin_hash) == (None, None)
    assert key not in extra.oidc
    assert extra.leftovers_deleted == [key]
    assert extra.forgotten == [key]
    assert world.audit[-1]['kind'] == 'user_deleted'
    assert world.audit[-1]['subject_user_key'] == key
    assert world.users[key].id is not None
    again = await accounts_tick.tick()
    assert again.tombstoned == []
    assert extra.forgotten == [key]
    assert world.kinds().count('user_deleted') == 1


@pytest.mark.asyncio
async def test_a_busy_tick_does_nothing(
    world: World, extra: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    @asynccontextmanager
    async def busy(_cls: int, _obj: int = 0) -> AsyncIterator[bool]:
        yield False

    monkeypatch.setattr(accounts_tick, 'tick_lock', busy)
    key = _due(world, extra)
    report = await accounts_tick.tick()
    assert report.skipped_busy is True
    assert world.users[key].state == 'deleting'


# --- on PostgreSQL (db tier, pending the wave run) -----------------------------------------


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_the_tombstone_satisfies_the_table_and_keeps_every_reference_valid(pg: Any) -> None:
    import psycopg
    from _accounts_rows import member, passkey, person, session
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn, state='deleting')
        conn.execute(
            "UPDATE users SET display_name = 'Ben', delete_after = now() - interval '1 minute', "
            "oidc_issuer = 'https://idp.example.test', oidc_subject = 'abc', pin_hash = 'x' "
            'WHERE user_key = %s',
            (key,),
        )
        passkey(conn, key)
        session(conn, key)
        conn.execute(
            "INSERT INTO user_source_roots (user_key, root_name) VALUES (%s, 'family')", (key,)
        )
        conn.execute(
            'INSERT INTO audit_events (kind, outcome, actor_user_key, subject_user_key) '
            "VALUES ('sign_in', 'ok', %s, %s)",
            (key, key),
        )
        project = make_project(conn, f'gone-{uuid.uuid4().hex[:8]}')
        member(conn, project, key)
        conn.execute('DELETE FROM projects WHERE id = %s', (project,))  # the delete job removed it
    report = await accounts_tick.tick()
    assert len(report.tombstoned) == 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT state, email, display_name, password_hash, pin_hash, oidc_subject, deleted_at '
            'FROM users WHERE user_key = %s',
            (key,),
        ).fetchall()[0]
        assert row[0] == 'deleted'
        assert row[1:6] == (None, '', None, None, None)
        assert row[6] is not None
        for table in ('passkeys', 'auth_flows', 'user_source_roots'):
            assert (
                conn.execute(
                    f'SELECT count(*) FROM {table} WHERE user_key = %s', (key,)
                ).fetchall()[0][0]
                == 0
            )
        kept = conn.execute(
            "SELECT count(*) FROM audit_events WHERE actor_user_key = %s AND kind = 'sign_in'",
            (key,),
        ).fetchall()[0][0]
        assert kept == 1
        done = conn.execute(
            "SELECT count(*) FROM audit_events WHERE kind = 'user_deleted' AND subject_user_key = %s",
            (key,),
        ).fetchall()[0][0]
        assert done == 1


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_the_tick_with_a_fake_clock_waits_for_the_grace_and_then_for_the_libraries(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from _accounts_rows import member, person
    from _research_seed import make_project

    projects = _Projects()
    projects.install(monkeypatch)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn, state='deleting')
        conn.execute(
            "UPDATE users SET delete_after = now() + interval '7 days' WHERE user_key = %s", (key,)
        )
        slug = f'lib-{uuid.uuid4().hex[:8]}'
        project = make_project(conn, slug)
        member(conn, project, key)
    now = dt.datetime.now(dt.UTC)
    early = await deletion.run_due(now=now)
    assert (early.started, early.tombstoned) == ({}, [])
    later = await deletion.run_due(now=now + dt.timedelta(days=8))
    assert projects.asked == [slug]
    assert later.tombstoned == []
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert (
            conn.execute('SELECT state FROM users WHERE user_key = %s', (key,)).fetchall()[0][0]
            == 'deleting'
        )
        conn.execute('DELETE FROM projects WHERE id = %s', (project,))
    last = await deletion.run_due(now=now + dt.timedelta(days=9))
    assert len(last.tombstoned) == 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert (
            conn.execute('SELECT state FROM users WHERE user_key = %s', (key,)).fetchall()[0][0]
            == 'deleted'
        )


async def _person_with_library(
    pg: Any, *, due_in: str = '7 days'
) -> tuple[int, uuid.UUID, str, uuid.UUID]:
    """A person being deleted in ``due_in`` who owns one library: key, public id, slug, project."""
    import psycopg
    from _accounts_rows import member, person
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn, state='deleting')
        public_id = conn.execute(
            'UPDATE users SET delete_after = now() + %s::interval WHERE user_key = %s RETURNING id',
            (due_in, key),
        ).fetchall()[0][0]
        slug = f'lib-{uuid.uuid4().hex[:8]}'
        project = make_project(conn, slug)
        member(conn, project, key)
    return key, public_id, slug, project


def _state_of(pg: Any, key: int) -> str:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return str(
            conn.execute('SELECT state FROM users WHERE user_key = %s', (key,)).fetchall()[0][0]
        )


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_a_cancel_that_meets_the_tick_asking_a_delete_waits_and_is_refused(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tick first, for a person whose days are over: the cancel waits for the row, then is
    refused."""
    import psycopg

    key, public_id, slug, project = await _person_with_library(pg, due_in='-1 minute')
    asking = asyncio.Event()
    waited: list[bool] = []

    async def cancel_when_asked() -> Any:
        await asking.wait()
        return await deletion.cancel(public_id, context=audit.AuditContext())

    cancelling = asyncio.create_task(cancel_when_asked())
    projects = _Projects()
    projects.install(monkeypatch)

    async def delete_project(*, slug: str, confirm: str | None, force: bool = False) -> None:
        asking.set()
        done, _ = await asyncio.wait({cancelling}, timeout=1.0)
        waited.append(not done)
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                "UPDATE projects SET status = 'deleting', pre_delete_status = status WHERE id = %s",
                (project,),
            )

    monkeypatch.setattr(project_delete, 'delete_project', delete_project)
    report = await deletion.run_due()
    assert report.started[public_id] == [slug]  # other tests' people are due too
    assert waited == [True]
    with pytest.raises(AccountRefusalError) as refused:
        await cancelling
    assert refused.value.code == 'delete_grace_over'
    assert _state_of(pg, key) == 'deleting'


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_a_tick_that_meets_a_cancel_waits_and_then_asks_nothing(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cancel first: it holds the person's row while the tick comes for the same person."""
    key, public_id, slug, _project = await _person_with_library(pg)
    projects = _Projects()
    projects.install(monkeypatch)
    locked, release = asyncio.Event(), asyncio.Event()
    record = audit.record_in

    async def held_record(*args: Any, **kwargs: Any) -> None:
        locked.set()
        await release.wait()
        await record(*args, **kwargs)

    monkeypatch.setattr(audit, 'record_in', held_record)
    cancelling = asyncio.create_task(deletion.cancel(public_id, context=audit.AuditContext()))
    await locked.wait()
    ticking = asyncio.create_task(
        deletion.run_due(now=dt.datetime.now(dt.UTC) + dt.timedelta(days=8))
    )
    done, _ = await asyncio.wait({ticking}, timeout=1.0)
    asked_while_held = list(projects.asked)
    release.set()
    await cancelling
    report = await ticking
    assert not done, 'the tick did not wait for the cancel'
    assert slug not in asked_while_held + projects.asked
    assert public_id not in report.started
    assert public_id not in report.tombstoned
    assert _state_of(pg, key) in ('active', 'pending')
