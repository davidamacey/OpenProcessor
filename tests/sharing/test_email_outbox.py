"""The outbox a writer fills: ``enqueue`` writes one row in the caller's transaction, nothing while email is not
set up, and the writer cannot read the row back. The database cases (``-m db``) run as the application role."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest
from _accounts_rows import person
from _sharing_rows import library

from src.config.accounts import account_settings
from src.config.smtp import smtp_settings
from src.db.repos import notifications
from src.db.session import async_session_factory, bind_user_actor, project_tx
from src.services.sharing.email import outbox
from src.services.sharing.email.outbox import OutboxError, enqueue


if TYPE_CHECKING:
    from collections.abc import Iterator

SHARE = str(uuid.uuid4())
USER = str(uuid.uuid4())


@pytest.fixture
def mail_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A mail account and an https public address."""
    monkeypatch.setenv('OP_SMTP_HOST', 'mail.example.test')
    monkeypatch.setenv('OP_SMTP_FROM', 'photos@example.test')
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test')
    smtp_settings.cache_clear()
    account_settings.cache_clear()
    yield
    smtp_settings.cache_clear()
    account_settings.cache_clear()


@pytest.fixture
def mail_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_SMTP_HOST', raising=False)
    monkeypatch.delenv('OP_PUBLIC_URL', raising=False)
    smtp_settings.cache_clear()
    account_settings.cache_clear()


class _Savepoint:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


class _Session:
    """A session that records what is executed."""

    def __init__(self) -> None:
        self.executed: list[Any] = []

    def begin_nested(self) -> _Savepoint:
        return _Savepoint()

    async def execute(self, statement: Any) -> None:
        self.executed.append(statement)


@pytest.mark.asyncio
async def test_nothing_is_written_while_the_mail_account_is_not_set(mail_off: None) -> None:
    session: Any = _Session()
    wrote = await enqueue(session, 1, 'album_shared', {'share_id': SHARE}, 'k1')
    assert wrote is False
    assert session.executed == []


@pytest.mark.asyncio
async def test_nothing_is_written_without_a_public_address(
    monkeypatch: pytest.MonkeyPatch, mail_on: None
) -> None:
    monkeypatch.delenv('OP_PUBLIC_URL')
    account_settings.cache_clear()
    session: Any = _Session()
    assert await enqueue(session, 1, 'album_shared', {'share_id': SHARE}, 'k1') is False
    assert session.executed == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('kind', 'payload'),
    [
        ('newsletter', {'share_id': SHARE}),
        ('album_shared', {'title': 'Summer 2026'}),
        ('album_shared', {'share_id': 'Sam'}),
        ('comment_added', {'share_id': SHARE, 'body': 'nice one'}),
        ('photos_added', {'share_id': SHARE, 'photo_ids': ['a.jpg']}),
        ('photos_added', {'share_id': SHARE, 'photo_ids': [SHARE] * (outbox.MAX_PHOTO_IDS + 1)}),
    ],
)
async def test_a_payload_that_is_not_ids_and_counts_is_refused(
    mail_on: None, kind: str, payload: dict[str, Any]
) -> None:
    fake: Any = _Session()
    with pytest.raises(OutboxError):
        await enqueue(fake, 1, kind, payload, 'k')


@pytest.mark.asyncio
async def test_an_account_link_keeps_its_link_in_the_payload(mail_on: None) -> None:
    session: Any = _Session()
    wrote = await enqueue(
        session,
        1,
        'account_link',
        {'url': 'https://photos.example.test/setup/abc', 'reset': False},
        'k',
    )
    assert wrote is True
    assert len(session.executed) == 1


def test_every_row_of_a_window_is_due_at_the_same_moment() -> None:
    inside = dt.datetime(2026, 12, 3, 10, 7, 31, tzinfo=dt.UTC)
    later = dt.datetime(2026, 12, 3, 10, 14, 59, tzinfo=dt.UTC)
    assert outbox.digest_due(inside) == outbox.digest_due(later)
    assert outbox.digest_due(inside) == dt.datetime(2026, 12, 3, 10, 15, tzinfo=dt.UTC)
    assert outbox.digest_due(dt.datetime(2026, 12, 3, 10, 15, tzinfo=dt.UTC)) == dt.datetime(
        2026, 12, 3, 10, 30, tzinfo=dt.UTC
    )


def test_the_photos_of_one_album_and_person_share_a_key_prefix() -> None:
    window = dt.datetime(2026, 12, 3, 10, 15, tzinfo=dt.UTC)
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    key = outbox.photos_added_key(SHARE, 7, window, [first, second])
    assert key.startswith(outbox.photos_added_prefix(SHARE, 7))
    assert key == outbox.photos_added_key(SHARE, 7, window, [second, first])
    assert key != outbox.photos_added_key(SHARE, 7, window, [first])
    assert key != outbox.photos_added_key(
        SHARE, 7, window + dt.timedelta(minutes=15), [first, second]
    )
    assert not outbox.photos_added_key(SHARE, 8, window, [first]).startswith(
        outbox.photos_added_prefix(SHARE, 7)
    )


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[notifications.OutboxRow]:
    rows: list[notifications.OutboxRow] = []

    async def many(_session: Any, batch: Any) -> None:
        rows.extend(batch)

    monkeypatch.setattr(notifications, 'insert_outbox_many', many)
    return rows


@pytest.mark.asyncio
async def test_each_person_gets_one_row_naming_the_photos_all_due_at_the_end_of_the_window(
    mail_on: None, written: list[notifications.OutboxRow]
) -> None:
    now = dt.datetime(2026, 12, 3, 10, 7, 31, tzinfo=dt.UTC)
    photos = [uuid.uuid4().hex for _ in range(3)]
    await outbox.tell_photos_added(cast('Any', object()), SHARE, [5, 6], photos, now=now)
    assert sorted(r.user_key for r in written) == [5, 6]
    assert {r.kind for r in written} == {'photos_added'}
    assert {r.send_after for r in written} == {outbox.digest_due(now)}
    for row in written:
        assert row.payload['share_id'] == SHARE
        assert sorted(row.payload['photo_ids']) == sorted(str(uuid.UUID(p)) for p in photos)
        assert row.dedupe_key.startswith(outbox.photos_added_prefix(SHARE, row.user_key))
    assert written[0].dedupe_key != written[1].dedupe_key


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'spelling', ['a.jpg', 'ABCDEF0123456789ABCDEF0123456789', '{' + 'a' * 32 + '}']
)
async def test_a_photo_id_that_is_not_a_wire_id_is_refused(
    mail_on: None, written: list[notifications.OutboxRow], spelling: str
) -> None:
    with pytest.raises(outbox.OutboxError, match='wire ids'):
        await outbox.tell_photos_added(cast('Any', object()), SHARE, [5], [spelling])
    assert written == []


@pytest.mark.asyncio
async def test_more_photos_than_one_row_may_name_are_split_over_rows(
    mail_on: None, written: list[notifications.OutboxRow]
) -> None:
    photos = [str(uuid.uuid4()) for _ in range(outbox.MAX_PHOTO_IDS + 1)]
    await outbox.tell_photos_added(cast('Any', object()), SHARE, [5], photos)
    assert sorted(len(r.payload['photo_ids']) for r in written) == [1, outbox.MAX_PHOTO_IDS]
    assert len({r.dedupe_key for r in written}) == 2


@pytest.mark.asyncio
async def test_nothing_is_written_for_no_one_no_photo_or_without_a_mail_account(
    mail_on: None, written: list[notifications.OutboxRow]
) -> None:
    await outbox.tell_photos_added(cast('Any', object()), SHARE, [], [str(uuid.uuid4())])
    await outbox.tell_photos_added(cast('Any', object()), SHARE, [5], [])
    assert written == []


@pytest.mark.asyncio
async def test_no_row_is_written_while_the_mail_account_is_not_set(
    mail_off: None, written: list[notifications.OutboxRow]
) -> None:
    await outbox.tell_photos_added(cast('Any', object()), SHARE, [5], [str(uuid.uuid4())])
    assert written == []


# --- against the database, as the application role --------------------------------------------------------


@pytest.fixture
def super_conn(pg: Any):
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


def _rows(conn: Any, user: int) -> list[tuple[Any, ...]]:
    return conn.execute(
        'SELECT kind, dedupe_key, payload, send_after <= now() FROM notification_outbox '
        'WHERE user_key = %s ORDER BY outbox_key',
        (user,),
    ).fetchall()


async def _write_as_owner(lib: Any, friend: int, *, fail: bool = False, key: str = 'k1') -> None:
    with bind_user_actor(lib.owner):
        async with async_session_factory()() as session, project_tx(session, lib.project):
            await enqueue(session, friend, 'album_shared', {'share_id': SHARE}, key)
            if fail:
                msg = 'the event failed after the row was written'
                raise RuntimeError(msg)


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_event_writes_one_row_for_another_person_in_its_own_transaction(
    super_conn: Any, bound_async_engine: Any, mail_on: None
) -> None:
    lib = library(super_conn, 'outbox-write')
    friend = person(super_conn)
    await _write_as_owner(lib, friend)
    rows = _rows(super_conn, friend)
    assert [(r[0], r[1], r[2], r[3]) for r in rows] == [
        ('album_shared', 'k1', {'share_id': SHARE}, True)
    ]
    await _write_as_owner(lib, friend)  # the same event again: no second row
    assert len(_rows(super_conn, friend)) == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_rolled_back_writer_leaves_no_row(
    super_conn: Any, bound_async_engine: Any, mail_on: None
) -> None:
    lib = library(super_conn, 'outbox-rollback')
    friend = person(super_conn)
    with pytest.raises(RuntimeError):
        await _write_as_owner(lib, friend, fail=True)
    assert _rows(super_conn, friend) == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_photos_added_of_one_window_are_rows_for_each_person_and_a_repeat_adds_none(
    super_conn: Any, bound_async_engine: Any, mail_on: None
) -> None:
    """Both people get a row, the same photos told twice in the window write no second row, and other photos
    told in it write theirs (the repeat's statement is refused whole and falls back to one row at a time)."""
    lib = library(super_conn, 'outbox-photos-added')
    one, two = person(super_conn), person(super_conn)
    now = dt.datetime(2026, 12, 3, 10, 7, tzinfo=dt.UTC)
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    for photos in ([first], [first], [first, second]):
        with bind_user_actor(lib.owner):
            async with async_session_factory()() as session, project_tx(session, lib.project):
                await outbox.tell_photos_added(session, SHARE, [one, two], photos, now=now)
    for user in (one, two):
        rows = _rows(super_conn, user)
        assert [r[0] for r in rows] == ['photos_added', 'photos_added']
        assert [sorted(r[2]['photo_ids']) for r in rows] == [[first], sorted([first, second])]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_writer_cannot_read_the_row_it_wrote_for_someone_else(
    super_conn: Any, bound_async_engine: Any, mail_on: None
) -> None:
    from sqlalchemy import text

    lib = library(super_conn, 'outbox-blind')
    friend = person(super_conn)
    with bind_user_actor(lib.owner):
        async with async_session_factory()() as session, project_tx(session, lib.project):
            await enqueue(
                session, friend, 'album_shared', {'share_id': SHARE}, f'blind-{uuid.uuid4()}'
            )
            seen = (
                await session.execute(text('SELECT count(*) FROM notification_outbox'))
            ).scalar_one()
    assert seen == 0
    assert len(_rows(super_conn, friend)) == 1


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize(('channel', 'rows'), [('admin', 0), ('email', 1)])
async def test_a_setup_link_is_queued_in_the_transaction_that_makes_it_only_by_email(
    super_conn: Any,
    bound_async_engine: Any,
    mail_on: None,
    channel: Literal['admin', 'email'],
    rows: int,
) -> None:
    from src.services.accounts import audit, sessions, setup_links
    from src.services.accounts.credentials import credential_tx

    friend = person(super_conn, state='pending')
    async with credential_tx('test setup link') as session:
        link = await setup_links.issue(
            session,
            user_key=friend,
            context=audit.AuditContext(),
            now=sessions.utc_now(),
            channel=channel,
        )
    assert link.queued is (rows == 1)
    found = _rows(super_conn, friend)
    assert len(found) == rows
    if rows:
        assert found[0][0] == 'account_link'
        assert found[0][2]['url'] == f'https://photos.example.test/setup/{link.token}'


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_setup_link_whose_transaction_fails_leaves_no_email(
    super_conn: Any, bound_async_engine: Any, mail_on: None
) -> None:
    from src.services.accounts import audit, sessions, setup_links
    from src.services.accounts.credentials import credential_tx

    friend = person(super_conn, state='pending')

    async def act_that_fails() -> None:
        async with credential_tx('test setup link') as session:
            await setup_links.issue(
                session,
                user_key=friend,
                context=audit.AuditContext(),
                now=sessions.utc_now(),
                channel='email',
            )
            msg = 'the admin act failed after the link was made'
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError):
        await act_that_fails()
    assert _rows(super_conn, friend) == []
    assert (
        super_conn.execute(
            "SELECT count(*) FROM auth_flows WHERE user_key = %s AND kind = 'setup'", (friend,)
        ).fetchone()[0]
        == 0
    )
