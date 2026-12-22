"""A public link from its making to its revoke, against a real PostgreSQL as the application role (chapter 15,
lane L-SL; ``-m db``).

The owner makes a link of the shared album (the eight-photo library of the exclusion tests), a visitor opens it,
gives the password and reads the photos through the guard; a rotate, a revoke, a password change and the sweep
end sessions; the refusals of an unknown, a revoked and an expired link are one 404; ``last_opened_at`` is one
write a minute; the zip of a link is withdrawn the moment a photo of it is hidden. The limiter is ``limits``'
memory storage (two limiter objects over one storage stand for two API processes: Valkey itself is not part of
the database tier) and the hasher is argon2-cffi's cheapest profile.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _share_registry import Registry
from argon2 import PasswordHasher
from argon2.profiles import CHEAPEST
from limits.aio.strategies import MovingWindowRateLimiter
from limits.storage import storage_from_string
from psycopg.types.json import Jsonb

from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory, bind_user_actor
from src.domain.wire_ids import to_wire
from src.schemas.curation.sharing import LinkCreate, LinkEdit, LinkOpen
from src.services.accounts import audit, hash_limiter, passwords, rate_limits
from src.services.periodic import share_sweep
from src.services.sharing import (
    credentials,
    guard,
    link_access,
    link_sessions,
    links,
    share_zip,
    views,
)


if TYPE_CHECKING:
    from _share_world import Shared

pytestmark = [pytest.mark.db, pytest.mark.asyncio]

PASSWORD = 'correct horse battery'
CONTEXT = audit.AuditContext()
ADDRESS = '203.0.113.7'
BASE = '/curation/s/00000000-0000-0000-0000-000000000009'


@pytest.fixture
def world(shared: Shared, monkeypatch: pytest.MonkeyPatch) -> Shared:
    storage = storage_from_string('async+memory://')
    monkeypatch.setattr(rate_limits, '_build_storage', lambda: storage)
    rate_limits._Process.limiter = None
    hash_limiter._Slots.limiter = None
    monkeypatch.setattr(passwords, '_hasher', lambda: PasswordHasher.from_parameters(CHEAPEST))
    monkeypatch.setattr(
        links.share_albums,
        'account_settings',
        lambda: SimpleNamespace(public_origin='https://photos.example.org'),
    )
    return shared


def _sql(world: Shared, statement: str, *args: Any) -> Any:
    return world.conn.execute(statement, args).fetchone()


def _owner_context(world: Shared) -> audit.AuditContext:
    return audit.AuditContext(actor_user_key=world.lib.owner)


async def _as_owner(world: Shared, call: Any) -> Any:
    slug = _sql(world, 'SELECT slug FROM projects WHERE id = %s', world.lib.project)[0]
    record = await Registry().lookup(slug)
    with bind_project(record), bind_user_actor(world.lib.owner):
        async with async_session_factory()() as session:
            return await call(session)


def _album_wire(world: Shared) -> str:
    return to_wire(
        _sql(world, 'SELECT entity_id FROM entities WHERE entity_key = %s', world.lib.album)[0]
    )


async def _make(world: Shared, **changes: Any) -> Any:
    body = LinkCreate(
        target='album', album_id=_album_wire(world), details='keep', password=PASSWORD, **changes
    )
    return await _as_owner(
        world,
        lambda session: links.create_link(
            session, world.lib.project, body, _owner_context(world), 8
        ),
    )


def _key_of(created: Any) -> str:
    return created.url.split('/s/#')[1]


async def _open(key: str, address: str = ADDRESS) -> link_access.Visit:
    return await link_access.open_link(LinkOpen(key=key), address=address, context=CONTEXT)


async def _unlock(created: Any, address: str = ADDRESS) -> link_access.Visit:
    visit = await _open(_key_of(created), address)
    return await link_access.accept_password(
        str(created.link.link_id), visit.token, PASSWORD, address=address, context=CONTEXT
    )


def _states(world: Shared, link_id: str) -> list[str]:
    return [
        r[0]
        for r in world.conn.execute(
            'SELECT s.state FROM share_link_sessions s JOIN share_links l ON l.link_key = s.link_key '
            'WHERE l.link_id = %s ORDER BY s.session_key',
            (link_id,),
        ).fetchall()
    ]


# --- making ------------------------------------------------------------------------------------------


async def test_the_row_holds_the_hash_of_the_key_and_of_the_password_and_never_the_keys(
    world: Shared,
) -> None:
    created = await _make(world)
    key = _key_of(created)
    row = _sql(
        world,
        'SELECT key_hash, password_hash, slug, target, details FROM share_links WHERE link_id = %s',
        created.link.link_id,
    )
    assert bytes(row[0]) == hashlib.sha256(key.encode()).digest()
    assert row[1].startswith('$argon2id$')
    assert PASSWORD not in row[1]
    assert (row[2], row[3], row[4]) == (None, 'album', 'keep')
    everything = world.conn.execute('SELECT detail::text FROM audit_events').fetchall()
    assert not [d for d in everything if key in d[0] or PASSWORD in d[0]]
    audited = world.conn.execute(
        "SELECT count(*) FROM audit_events WHERE kind = 'share_link_created'"
    ).fetchone()[0]
    assert audited == 1


async def test_the_owner_lists_the_link_and_its_photos_without_the_key(world: Shared) -> None:
    created = await _make(world)
    shown = await _as_owner(
        world,
        lambda session: links.list_links(
            session, world.lib.project, share_id=None, after=None, limit=50
        ),
    )
    (link,) = shown.links
    assert link.link_id == str(created.link.link_id)
    assert link.has_password is True
    assert link.state == 'active'
    assert 0 < (link.n_photos or 0) <= 6
    assert _key_of(created) not in shown.model_dump_json()
    assert shown.next_cursor is None


# --- opening and the password ---------------------------------------------------------------------------


async def test_a_visitor_opens_the_link_gives_the_password_and_reads_its_photos(
    world: Shared,
) -> None:
    created = await _make(world)
    gate = await _open(_key_of(created))
    assert gate.gate.needs_password is True
    assert _states(world, str(created.link.link_id)) == ['gate']
    visit = await link_access.accept_password(
        str(created.link.link_id), gate.token, PASSWORD, address=ADDRESS, context=CONTEXT
    )
    assert visit.token is not None
    assert visit.token != gate.token
    assert _states(world, str(created.link.link_id)) == ['open']
    assert (
        await link_sessions.read(gate.token or '') is None
    )  # the gate's token is worth nothing now
    found = await link_sessions.read(visit.token)
    assert found is not None
    async with guard.link_binding(str(created.link.link_id), found, method='GET') as scope:
        page = await views.photo_page(scope, None, 50, base=BASE)
        shown = await link_access.link_view(scope, found)
    assert len(page.photos) == page.total == shown.n_photos
    assert shown.title is None
    opened = world.conn.execute(
        "SELECT count(*) FROM audit_events WHERE kind = 'share_link_opened'"
    ).fetchone()[0]
    assert opened == 1
    assert _sql(
        world, 'SELECT last_opened_at FROM share_links WHERE link_id = %s', created.link.link_id
    )[0]


async def test_a_wrong_password_is_audited_and_ten_lock_the_link_across_two_processes(
    world: Shared,
) -> None:
    created = await _make(world)
    gate = await _open(_key_of(created))
    storage = rate_limits._limiter().storage
    for _attempt in range(10):
        rate_limits._Process.limiter = MovingWindowRateLimiter(storage)  # another process each time
        with pytest.raises(link_access.WrongPasswordError):
            await link_access.accept_password(
                str(created.link.link_id), gate.token, 'not it', address=ADDRESS, context=CONTEXT
            )
    rate_limits._Process.limiter = MovingWindowRateLimiter(storage)
    with pytest.raises(link_access.LinkLockedError):
        await link_access.accept_password(
            str(created.link.link_id), gate.token, PASSWORD, address=ADDRESS, context=CONTEXT
        )
    failed = world.conn.execute(
        "SELECT count(*) FROM audit_events WHERE kind = 'share_link_password_failed'"
    ).fetchone()[0]
    assert failed == 10
    assert _states(world, str(created.link.link_id)) == ['gate']


async def test_a_password_change_ends_the_sessions(world: Shared) -> None:
    created = await _make(world)
    await _unlock(created)
    assert _states(world, str(created.link.link_id)) == ['open']
    await _as_owner(
        world,
        lambda session: links.edit_link(
            session,
            world.lib.project,
            str(created.link.link_id),
            LinkEdit(password='a new passphrase'),
            _owner_context(world),
            8,
        ),
    )
    assert _states(world, str(created.link.link_id)) == []


async def test_rotating_kills_the_old_key_and_ends_the_sessions_and_a_revoke_ends_the_link(
    world: Shared,
) -> None:
    created = await _make(world)
    old_key = _key_of(created)
    visit = await _unlock(created)
    rotated = await _as_owner(
        world,
        lambda session: links.rotate_link(
            session, world.lib.project, str(created.link.link_id), _owner_context(world)
        ),
    )
    assert _key_of(rotated) != old_key
    assert _states(world, str(created.link.link_id)) == []
    assert await link_sessions.read(visit.token or '') is None
    with pytest.raises(RequestRejectedError) as old:
        await _open(old_key)
    assert old.value.status_code == 404
    fresh = await _open(_key_of(rotated))
    assert fresh.gate.link_id == str(created.link.link_id)
    await _as_owner(
        world,
        lambda session: links.revoke_link(
            session, world.lib.project, str(created.link.link_id), _owner_context(world)
        ),
    )
    assert _states(world, str(created.link.link_id)) == []
    with pytest.raises(RequestRejectedError) as revoked:
        await _open(_key_of(rotated))
    assert revoked.value.status_code == 404


async def test_unknown_revoked_and_revoked_and_expired_are_one_404_body_and_expired_alone_is_410(
    world: Shared,
) -> None:
    keys = {name: _key_of(await _make(world)) for name in ('revoked', 'both', 'expired')}
    world.conn.execute(
        "UPDATE share_links SET revoked_at = now() WHERE key_hash = sha256(convert_to(%s, 'UTF8'))",
        (keys['revoked'],),
    )
    world.conn.execute(
        "UPDATE share_links SET revoked_at = now(), expires_at = now() - interval '1 day' "
        "WHERE key_hash = sha256(convert_to(%s, 'UTF8'))",
        (keys['both'],),
    )
    world.conn.execute(
        "UPDATE share_links SET expires_at = now() - interval '1 second' "
        "WHERE key_hash = sha256(convert_to(%s, 'UTF8'))",
        (keys['expired'],),
    )
    bodies = []
    for key in ('nobody-made-this-key-' + 'x' * 22, keys['revoked'], keys['both']):
        with pytest.raises(RequestRejectedError) as refused:
            await _open(key)
        bodies.append((refused.value.status_code, refused.value.detail))
    assert len({repr(b) for b in bodies}) == 1
    assert bodies[0][0] == 404
    with pytest.raises(RequestRejectedError) as gone:
        await _open(keys['expired'])
    assert gone.value.status_code == 410


async def test_a_slug_link_opens_by_its_address_and_needs_its_password(world: Shared) -> None:
    created = await _make(world, slug='grandma-photos')
    assert created.url == 'https://photos.example.org/s/grandma-photos'
    gate = await link_access.open_link(
        LinkOpen(slug='grandma-photos'), address=ADDRESS, context=CONTEXT
    )
    assert gate.gate.needs_password is True
    with pytest.raises(RequestRejectedError) as taken:
        await _make(world, slug='grandma-photos')
    assert taken.value.detail['error'] == 'share_slug_taken'
    with pytest.raises(RequestRejectedError) as nobody:
        await link_access.open_link(
            LinkOpen(slug='nobody-here-at-all'), address=ADDRESS, context=CONTEXT
        )
    assert nobody.value.status_code == 404


async def test_last_opened_is_written_at_most_once_a_minute(world: Shared) -> None:
    created = await _make(world)
    link_key = _sql(
        world, 'SELECT link_key FROM share_links WHERE link_id = %s', created.link.link_id
    )[0]
    await credentials.touch_link(link_key)
    first = _sql(world, 'SELECT last_opened_at FROM share_links WHERE link_key = %s', link_key)[0]
    await credentials.touch_link(link_key)
    assert (
        _sql(world, 'SELECT last_opened_at FROM share_links WHERE link_key = %s', link_key)[0]
        == first
    )
    world.conn.execute(
        "UPDATE share_links SET last_opened_at = now() - interval '2 minutes' WHERE link_key = %s",
        (link_key,),
    )
    await credentials.touch_link(link_key)
    assert _sql(world, 'SELECT last_opened_at FROM share_links WHERE link_key = %s', link_key)[
        0
    ] > first - dt.timedelta(minutes=1)


# --- the sweep -------------------------------------------------------------------------------------------


async def test_the_sweep_deletes_what_it_should_and_no_live_session(world: Shared) -> None:
    created = await _make(world)
    link_key = _sql(
        world, 'SELECT link_key FROM share_links WHERE link_id = %s', created.link.link_id
    )[0]
    live = await _unlock(created)
    for hours in (-2, -1):
        world.conn.execute(
            'INSERT INTO share_link_sessions (project_id, link_key, token_hash, state, expires_at) '
            "VALUES (%s, %s, sha256(convert_to(gen_random_uuid()::text, 'UTF8')), 'open', "
            "now() + %s * interval '1 hour')",
            (world.lib.project, link_key, hours),
        )
    report = await share_sweep.tick()
    assert report.expired_sessions == 2
    assert _states(world, str(created.link.link_id)) == ['open']
    assert await link_sessions.read(live.token or '') is not None


# --- the zip -----------------------------------------------------------------------------------------------


async def test_the_zip_of_a_link_is_withdrawn_when_a_photo_of_it_is_hidden(
    world: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = await _make(world)
    visit = await _unlock(created)
    found = await link_sessions.read(visit.token or '')
    assert found is not None
    link_id = created.link.link_id
    async with guard.link_binding(str(link_id), found, method='GET') as scope:
        assert isinstance(scope.source, guard.LinkPhotos | guard.LinkAlbum)
        async with views.share_read(scope) as session:
            chosen = await share_zip.link_photos(
                session, scope.project_id, scope.source, scope.rule
            )
        assert chosen.keys
        export = uuid.uuid4()
        world.conn.execute(
            'INSERT INTO jobs (id, project_id, kind, scope, queue, status, max_queue_wait, requested_by, '
            "finished_at, params, result) VALUES (%s, %s, 'share_zip', %s, 'library', 'completed', "
            "interval '2 hours', 'link', now(), %s, %s::jsonb)",
            (
                export,
                world.lib.project,
                str(link_id),
                Jsonb({'n_photos': 1, 'location': scope.details}),
                '{"key": "store/x/77.zip", "size_bytes": 1, "photo_keys": ['
                + ','.join(str(k) for k in chosen.keys)
                + ']}',
            ),
        )
        monkeypatch.setattr(share_zip, '_file_present', lambda _key: True)
        ready = await share_zip.read_zip(scope, link_id, str(export))
        assert ready.state == 'completed'
        # the owner's own zip job id (another kind) and another link's zip are the one 404
        other = uuid.uuid4()
        world.conn.execute(
            'INSERT INTO jobs (id, project_id, kind, scope, queue, status, max_queue_wait, requested_by, '
            "finished_at, params, result) VALUES (%s, %s, 'library_zip', '', 'library', 'completed', "
            "interval '2 hours', 'api', now(), '{}', '{\"key\": \"store/x/1.zip\"}')",
            (other, world.lib.project),
        )
        with pytest.raises(RequestRejectedError) as refused:
            await share_zip.read_zip(scope, link_id, str(other))
        assert refused.value.status_code == 404
        world.conn.execute(
            'UPDATE photo_state SET hidden = true WHERE photo_key = %s', (chosen.keys[0],)
        )
        with pytest.raises(RequestRejectedError) as stale:
            await share_zip.read_zip(scope, link_id, str(export))
        assert stale.value.status_code == 410
        assert stale.value.detail['error'] == 'share_zip_stale'
