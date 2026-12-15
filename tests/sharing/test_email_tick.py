"""``op.periodic.share_notify`` against the database as the application role, with a fake ``smtplib.SMTP`` (no
mail is sent): what is sent, what ends unsent and why, the digest, the retries, the unsubscribe and the setup
link. Pending the wave run for the CI that has no Docker."""

from __future__ import annotations

import datetime as dt
import smtplib
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _accounts_rows import person
from _exclusion_worlds import _sql
from _sharing_rows import library

from src.config.accounts import account_settings
from src.config.smtp import smtp_settings
from src.services.periodic import share_notify
from src.services.sharing.email import prefs


if TYPE_CHECKING:
    from collections.abc import Iterator
    from email.message import EmailMessage

pytestmark = [pytest.mark.db, pytest.mark.asyncio]
NOW = dt.datetime.now(dt.UTC)


@pytest.fixture(autouse=True)
def mail_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv('OP_SMTP_HOST', 'mail.example.test')
    monkeypatch.setenv('OP_SMTP_FROM', 'photos@example.test')
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test')
    smtp_settings.cache_clear()
    account_settings.cache_clear()
    yield
    smtp_settings.cache_clear()
    account_settings.cache_clear()


@pytest.fixture
def conn(pg: Any) -> Iterator[Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        # the database is the module's: a row another test left pending is not this test's to send
        c.execute('UPDATE notification_outbox SET sent_at = now() WHERE sent_at IS NULL')
        yield c


class Server:
    """A fake ``smtplib.SMTP`` connection."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.messages: list[EmailMessage] = []
        self.fail = fail
        self.opened = 0

    def connector(self, _settings: Any) -> Any:
        self.opened += 1
        return self

    def send_message(self, message: EmailMessage) -> dict[str, Any]:
        if self.fail is not None:
            raise self.fail
        self.messages.append(message)
        return {}

    def quit(self) -> None:
        return None

    def close(self) -> None:
        return None


def _row(
    conn: Any, user: int, kind: str, payload: dict[str, Any], key: str | None = None, **cols: Any
) -> int:
    import json

    sent = {'send_after': "now() - interval '1 minute'", **cols}
    return conn.execute(
        'INSERT INTO notification_outbox (user_key, kind, payload, dedupe_key, send_after) '
        f'VALUES (%s, %s, %s::jsonb, %s, {sent["send_after"]}) RETURNING outbox_key',
        (user, kind, json.dumps(payload), key or f'{kind}:{uuid.uuid4()}'),
    ).fetchone()[0]


def _state(conn: Any, key: int) -> dict[str, Any]:
    names = ('sent_at', 'attempts', 'last_error_code', 'payload', 'later')
    row = conn.execute(
        'SELECT sent_at, attempts, last_error_code, payload, send_after > now() '
        'FROM notification_outbox WHERE outbox_key = %s',
        (key,),
    ).fetchone()
    return dict(zip(names, row, strict=True))


def _share_id(conn: Any, share_key: int) -> str:
    return str(
        conn.execute(
            'SELECT share_id FROM album_shares WHERE share_key = %s', (share_key,)
        ).fetchone()[0]
    )


def _user_id(conn: Any, user_key: int) -> str:
    return str(conn.execute('SELECT id FROM users WHERE user_key = %s', (user_key,)).fetchone()[0])


async def test_an_invitation_is_sent_once_and_the_row_is_marked_after_the_server_accepted_it(
    conn: Any, bound_async_engine: Any
) -> None:
    lib = library(conn, 'tick-invite')
    friend = person(conn)
    key = _row(
        conn,
        friend,
        'album_shared',
        {'share_id': _share_id(conn, lib.share), 'by': _user_id(conn, lib.owner)},
    )
    server = Server()
    report = await share_notify.tick(connector=server.connector)
    assert (report.sent, report.failed) == (1, 0)
    [message] = server.messages
    assert message['List-Unsubscribe'].startswith(
        '<https://photos.example.test/curation/notifications/unsubscribe/'
    )
    assert message['List-Unsubscribe-Post'] == 'List-Unsubscribe=One-Click'
    state = _state(conn, key)
    assert state['sent_at'] is not None
    assert state['last_error_code'] is None
    again = await share_notify.tick(connector=server.connector)
    assert again.sent == 0
    assert len(server.messages) == 1


async def test_a_failed_send_keeps_the_row_moves_it_later_and_ends_it_after_six_attempts(
    conn: Any, bound_async_engine: Any
) -> None:
    lib = library(conn, 'tick-fail')
    friend = person(conn)
    key = _row(conn, friend, 'album_shared', {'share_id': _share_id(conn, lib.share)})
    server = Server(fail=smtplib.SMTPServerDisconnected('gone'))
    report = await share_notify.tick(connector=server.connector)
    assert report.failed == 1
    state = _state(conn, key)
    assert (state['sent_at'], state['attempts'], state['last_error_code'], state['later']) == (
        None, 1, 'smtp_unreachable', True,
    )  # fmt: skip
    conn.execute(
        "UPDATE notification_outbox SET attempts = 5, send_after = now() - interval '1 minute' "
        'WHERE outbox_key = %s',
        (key,),
    )
    await share_notify.tick(connector=server.connector)
    final = _state(conn, key)
    assert (final['attempts'], final['last_error_code']) == (6, 'smtp_unreachable')
    assert final['sent_at'] is not None  # final: it is not tried again


async def test_a_kind_that_is_switched_off_is_not_sent(conn: Any, bound_async_engine: Any) -> None:
    lib = library(conn, 'tick-off')
    friend = person(conn)
    conn.execute(
        "INSERT INTO notification_prefs (user_key, kind, email, unsubscribe_hash) VALUES (%s, 'album_shared', false, "
        "sha256(convert_to(gen_random_uuid()::text, 'UTF8')))",
        (friend,),
    )
    key = _row(conn, friend, 'album_shared', {'share_id': _share_id(conn, lib.share)})
    server = Server()
    report = await share_notify.tick(connector=server.connector)
    assert report.sent == 0
    assert server.messages == []
    assert _state(conn, key)['last_error_code'] == 'kind_off'


@pytest.mark.parametrize(
    ('state', 'email', 'code'),
    [('disabled', 'a@example.test', 'not_active'), ('active', None, 'no_address')],
)
async def test_a_person_who_is_not_active_or_has_no_address_gets_nothing(
    conn: Any, bound_async_engine: Any, state: str, email: str | None, code: str
) -> None:
    lib = library(conn, 'tick-person')
    friend = person(conn, state=state, email=email)
    if email is None:
        conn.execute('UPDATE users SET email = NULL WHERE user_key = %s', (friend,))
    key = _row(conn, friend, 'album_shared', {'share_id': _share_id(conn, lib.share)})
    server = Server()
    await share_notify.tick(connector=server.connector)
    assert server.messages == []
    assert _state(conn, key)['last_error_code'] == code


async def test_nothing_is_sent_while_the_public_address_is_not_https(
    conn: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(conn, 'tick-http')
    friend = person(conn)
    key = _row(conn, friend, 'album_shared', {'share_id': _share_id(conn, lib.share)})
    monkeypatch.setenv('OP_PUBLIC_URL', 'http://photos.example.test')
    account_settings.cache_clear()
    server = Server()
    report = await share_notify.tick(connector=server.connector)
    assert report.disabled
    assert server.messages == []
    assert _state(conn, key)['sent_at'] is None  # it waits


async def test_an_unsubscribe_from_an_email_turns_that_kind_off_for_the_next_one(
    conn: Any, bound_async_engine: Any
) -> None:
    lib = library(conn, 'tick-unsub')
    friend = person(conn)
    share = _share_id(conn, lib.share)
    _row(conn, friend, 'album_shared', {'share_id': share})
    server = Server()
    await share_notify.tick(connector=server.connector)
    token = server.messages[0]['List-Unsubscribe'].strip('<>').rsplit('/', 1)[1]
    await prefs.unsubscribe('not-a-token')  # an unknown token does nothing and says nothing
    view = await prefs.view_of(token)
    assert view is not None
    assert view.kind == 'album_shared'
    await prefs.unsubscribe(token)
    assert conn.execute(
        "SELECT email FROM notification_prefs WHERE user_key = %s AND kind = 'album_shared'",
        (friend,),
    ).fetchone() == (False,)
    # the same token is in the next email of that kind to that person, so an old link keeps working
    assert prefs.token_for(friend, 'album_shared') == token
    key = _row(conn, friend, 'album_shared', {'share_id': share})
    await share_notify.tick(connector=server.connector)
    assert len(server.messages) == 1
    assert _state(conn, key)['last_error_code'] == 'kind_off'


async def test_a_setup_link_is_sent_to_a_person_still_pending_and_is_emptied_once_sent(
    conn: Any, bound_async_engine: Any
) -> None:
    friend = person(conn, state='pending')
    key = _row(
        conn,
        friend,
        'account_link',
        {'url': 'https://photos.example.test/setup/abc', 'reset': False},
    )
    server = Server()
    await share_notify.tick(connector=server.connector)
    [message] = server.messages
    body = message.get_body(('plain',))
    assert body is not None
    assert 'https://photos.example.test/setup/abc' in body.get_content()
    assert message['List-Unsubscribe'] is None
    state = _state(conn, key)
    assert state['sent_at'] is not None
    assert state['payload'] == {}


async def test_twenty_photos_added_to_an_album_are_one_email_with_the_count_taken_now(
    world: dict[str, Any], conn: Any, bound_async_engine: Any
) -> None:
    project, keys, ids = world['project'], world['keys'], world['ids']
    album = conn.execute(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'album') RETURNING entity_key",
        (project,),
    ).fetchone()[0]
    for k in keys[:6]:
        conn.execute(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, position) '
            "VALUES (%s, %s, 'photo', %s, 'human', %s)",
            (album, project, k, float(k)),
        )
    share = conn.execute(
        "INSERT INTO album_shares (project_id, album_entity_key, details) VALUES (%s, %s, 'keep') RETURNING share_id",
        (project, album),
    ).fetchone()[0]
    _sql(world['pg'], 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', keys[1])
    _sql(world['pg'], "UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", keys[2])
    friend = person(conn)
    # 20 additions: each photo of the world is named, some twice; two are not in the album, one is hidden, one a video (counted: a share lists videos)
    names = [str(uuid.UUID(ids[k])) for k in keys] * 3
    for n, name in enumerate(names[:20]):
        _row(
            conn, friend, 'photos_added', {'share_id': str(share), 'photo_ids': [name]},
            key=f'photos_added:{share}:{friend}:{n}',
        )  # fmt: skip
    server = Server()
    report = await share_notify.tick(connector=server.connector)
    assert report.sent == 1
    [message] = server.messages
    assert message['Subject'].startswith('5 new in ')  # six members, one hidden; the video counts
    assert conn.execute(
        'SELECT count(*) FROM notification_outbox WHERE user_key = %s AND sent_at IS NOT NULL',
        (friend,),
    ).fetchone() == (20,)


async def test_a_digest_with_nothing_left_shared_sends_no_email(
    world: dict[str, Any], conn: Any, bound_async_engine: Any
) -> None:
    project, keys, ids = world['project'], world['keys'], world['ids']
    album = conn.execute(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'album') RETURNING entity_key",
        (project,),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, position) '
        "VALUES (%s, %s, 'photo', %s, 'human', 1)",
        (album, project, keys[0]),
    )
    share = conn.execute(
        "INSERT INTO album_shares (project_id, album_entity_key, details) VALUES (%s, %s, 'keep') RETURNING share_id",
        (project, album),
    ).fetchone()[0]
    _sql(world['pg'], 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', keys[0])
    friend = person(conn)
    key = _row(
        conn,
        friend,
        'photos_added',
        {'share_id': str(share), 'photo_ids': [str(uuid.UUID(ids[keys[0]]))]},
    )
    server = Server()
    await share_notify.tick(connector=server.connector)
    assert server.messages == []
    assert _state(conn, key)['last_error_code'] == 'nothing_shared'


async def test_a_person_s_choices_start_all_on_and_a_change_turns_one_kind_off(
    conn: Any, bound_async_engine: Any
) -> None:
    from src.schemas.curation.sharing_account import NotificationChange, NotificationPrefsPut

    friend = person(conn)
    start = await prefs.read(friend)
    assert [p.email for p in start.prefs] == [True, True, True, True]
    assert start.mail_configured is True
    assert start.sentence is None
    after = await prefs.change(
        friend, NotificationPrefsPut(changes=[NotificationChange(kind='photos_added', email=False)])
    )
    assert {p.kind: p.email for p in after.prefs}['photos_added'] is False
    assert {p.kind: p.email for p in after.prefs}['album_shared'] is True
    # the one-click link of that kind in a later email is the token whose hash the row now holds
    assert await prefs.view_of(prefs.token_for(friend, 'photos_added')) is not None


async def test_a_permanent_refusal_ends_the_row_after_one_try(
    conn: Any, bound_async_engine: Any
) -> None:
    lib = library(conn, 'tick-permanent')
    friend = person(conn)
    key = _row(conn, friend, 'album_shared', {'share_id': _share_id(conn, lib.share)})
    refused = smtplib.SMTPSenderRefused(550, b'no', 'photos@example.test')
    report = await share_notify.tick(connector=Server(fail=refused).connector)
    assert report.failed == 1
    state = _state(conn, key)
    assert (state['attempts'], state['last_error_code']) == (1, 'smtp_refused')
    assert state['sent_at'] is not None  # a 5yz answer: final, not tried again
