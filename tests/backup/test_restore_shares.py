"""Sharing across a restore and its undo: nothing ended since comes back.

Offline: the rules (which restored rows go, which take the live limits), what the undo carries and in which
direction, and a send that fails. Against PostgreSQL (``-m db``, pending the wave run): the two databases of
``test_restore_accounts``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _accounts_rows import api_key, owner_key, person
from _sharing_rows import entity, grant, group, group_member, library, link, partner
from fixtures.postgres import point_settings_at

from backup.test_restore_accounts import Pair, _as, pair
from backup.test_restore_prepare import STAMP, TARGET, state_file
from src.clients import task_queue
from src.config.database import DatabaseSettings
from src.db.repos import backup_runs as runs_repo, backup_shares
from src.services.backup import finish, restore, restore_accounts as accounts, restore_shares
from src.utils import maintenance_state


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fixtures.postgres import PgDatabase


__all__ = ['pair', 'state_file']

LINK_ID = uuid.UUID('00000000-0000-7000-8000-0000000000a1')
GONE_ID = uuid.UUID('00000000-0000-7000-8000-0000000000a2')
SINCE_ID = uuid.UUID('00000000-0000-7000-8000-0000000000a3')
RESTORED_AT = dt.datetime(2026, 12, 1, 3, tzinfo=dt.UTC)
LIVE = 'openprocessor'


# --- the rules, with no database -----------------------------------------------------------------------------


def test_a_row_live_no_longer_grants_goes_and_the_rest_take_the_live_limits() -> None:
    page = [{'key': 1, 'wire': LINK_ID}, {'key': 2, 'wire': GONE_ID}]
    gone, updates = restore_shares.plan_rows(page, {LINK_ID: {'allow_download': False}}, set())
    assert gone == [2]
    assert updates == [{'b_key': 1, 'allow_download': False}]


def test_a_row_the_restore_never_carried_is_left_alone_by_the_undo() -> None:
    page = [{'key': 3, 'wire': SINCE_ID}, {'key': 2, 'wire': GONE_ID}]
    gone, updates = restore_shares.plan_rows(page, {}, {str(SINCE_ID)})
    assert gone == [2]
    assert updates == []


def test_a_group_member_is_matched_by_the_key_the_person_has_on_each_side() -> None:
    """The install owner's key can differ between the two databases."""
    restored = [
        {'group_id': LINK_ID, 'group_key': 4, 'user_key': 1},
        {'group_id': LINK_ID, 'group_key': 4, 'user_key': 2},
        {'group_id': LINK_ID, 'group_key': 4, 'user_key': 8},
    ]
    live = {(LINK_ID, 7)}
    removed = restore_shares.plan_held(restored, 'group_id', live, {7: 1}, {(str(LINK_ID), 8)})
    assert removed == [{'group_id': LINK_ID, 'group_key': 4, 'user_key': 2}]


@pytest.mark.parametrize('from_backup', [False, True])
def test_shares_are_narrowed_unless_the_accounts_came_from_the_backup(
    monkeypatch: pytest.MonkeyPatch, from_backup: bool
) -> None:
    """An empty new install grants nothing, so it narrows nothing."""
    called: list[Any] = []

    def people(_live: Any, _restored: Any, out: Any) -> dict[int, int]:
        out.from_backup = from_backup
        return {1: 2}

    def shares(_live: Any, _restored: Any, key_map: Any, since: Any) -> Any:
        called.append((key_map, since))
        return restore_shares.SharesCarried(ended=3)

    monkeypatch.setattr(accounts, '_carry_people', people)
    monkeypatch.setattr(accounts, '_carry_keys', lambda *_a: None)
    monkeypatch.setattr(accounts, '_carry_audit', lambda *_a: 0)
    monkeypatch.setattr(accounts.repo, 'advance_sequences', lambda _s: None)
    monkeypatch.setattr(accounts.repo, 'clear_auth_flows', lambda _s: 0)
    cleared: list[Any] = []
    monkeypatch.setattr(accounts.repo, 'clear_connect_codes', cleared.append, raising=False)
    rules: list[Any] = []
    monkeypatch.setattr(accounts, '_carry_sign_in', lambda *a: rules.append(a), raising=False)
    monkeypatch.setattr(accounts, '_revoke_keys_live_lacks', lambda *a: 0)
    monkeypatch.setattr(
        accounts.restore_visibility,
        'carry_visibility',
        lambda *a: accounts.restore_visibility.Carried(),
    )
    monkeypatch.setattr(restore_shares, 'carry_shares', shares)
    since = {'share_links': [str(SINCE_ID)]}
    unused: Any = object()  # the carried steps are replaced
    out = accounts.copy_live_security_state(unused, unused, since_the_dump=since)
    assert called == ([] if from_backup else [({1: 2}, since)])
    assert out.as_detail()['shares_ended'] == (0 if from_backup else 3)
    assert cleared == [unused]
    assert len(rules) == (0 if from_backup else 1)


class _Db:
    """What one database holds of the grants that have no public-id row of their own."""

    def __init__(
        self, roots: set[Any], models: set[Any], calendars: dict[int, tuple[uuid.UUID, Any]]
    ) -> None:
        self.roots = set(roots)
        """``(user_key, root_name)``."""
        self.models = set(models)
        """``(model_id, consumer_project_id)``."""
        self.calendars = dict(calendars)
        """``account_key`` to ``(account_id, secret)``."""


class _GrantsRepo:
    """The repository over two ``_Db``; it holds no sharing rows."""

    SHARED = ()
    USER_GROUPS = None

    @staticmethod
    def row_pages(_db: _Db, _shared: Any) -> list[Any]:
        return []

    @staticmethod
    def exit_pages(_db: _Db) -> list[Any]:
        return []

    @staticmethod
    def optout_pages(_db: _Db) -> list[Any]:
        return []

    @staticmethod
    def source_grant_pages(db: _Db) -> list[Any]:
        return [[{'user_key': u, 'root_name': r} for u, r in sorted(db.roots)]]

    @staticmethod
    def remove_source_grants(db: _Db, rows: Any) -> None:
        db.roots -= {(r['b_user'], r['b_root']) for r in rows}

    @staticmethod
    def model_share_pages(db: _Db) -> list[Any]:
        return [[{'model_id': m, 'consumer_project_id': c} for m, c in sorted(db.models)]]

    @staticmethod
    def remove_model_shares(db: _Db, rows: Any) -> None:
        db.models -= {(r['b_model'], r['b_consumer']) for r in rows}

    @staticmethod
    def calendar_secret_pages(db: _Db) -> list[Any]:
        return [
            [
                {
                    'account_key': key,
                    'account_id': account,
                    'secret_ciphertext': secret,
                    'secret_key_id': 'k',
                    'scopes': [],
                    'status': 'active',
                }
                for key, (account, secret) in sorted(db.calendars.items())
                if secret is not None
            ]
        ]

    @staticmethod
    def set_calendar_secrets(db: _Db, rows: Any) -> None:
        for row in rows:
            account, _ = db.calendars[row['b_key']]
            db.calendars[row['b_key']] = (account, row['secret_ciphertext'])


def test_removed_source_folders_model_shares_and_calendar_passwords_stay_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prepare and then its undo; the person's key is 7 in the live database and 1 in the copy."""
    monkeypatch.setattr(restore_shares, 'repo', _GrantsRepo)
    model, kept_on, ended, since_on = (uuid.UUID(int=n) for n in (1, 2, 3, 4))
    account, dropped, purged = (uuid.UUID(int=n) for n in (5, 6, 7))
    live: Any = _Db(
        {(7, 'photos'), (7, 'since')},
        {(model, kept_on), (model, since_on)},
        {1: (account, b'new'), 2: (dropped, None)},
    )
    copy: Any = _Db(
        {(1, 'photos'), (1, 'removed')},
        {(model, kept_on), (model, ended)},
        {1: (account, b'old'), 2: (dropped, b'gone'), 3: (purged, b'gone')},
    )

    done: Any = restore_shares.carry_shares(live, copy, {7: 1}, None)

    assert copy.roots == {(1, 'photos')}
    assert copy.models == {(model, kept_on)}
    assert copy.calendars == {1: (account, b'new'), 2: (dropped, None), 3: (purged, None)}
    assert done.since_the_dump == {
        'user_source_roots': [['since', 7]],
        'model_shares': [[str(model), str(since_on)]],
    }

    # after the restore a person removes a folder, ends a share and disconnects the calendar; then the undo
    copy.roots = set()
    copy.models = set()
    copy.calendars[1] = (account, None)
    restore_shares.carry_shares(copy, live, {1: 7}, done.since_the_dump)

    assert live.roots == {(7, 'since')}
    assert live.models == {(model, since_on)}
    assert live.calendars[1] == (account, None)


@pytest.mark.parametrize(
    ('live', 'copy', 'written'),
    [
        (
            ({'sign_in': {'password_sign_in': False}, 'phones': 'new'}, 4),
            ({'sign_in': {'oidc_issuer': 'https://old.example'}, 'phones': 'old'}, 2),
            [({'sign_in': {'password_sign_in': False}, 'phones': 'old'}, 2)],
        ),
        # the other sections stay for the upgrade's imported settings to fill (``restore_settings``)
        (({'sign_in': 'off', 'phones': 'new'}, 4), None, [({'sign_in': 'off'}, 0)]),
        (({'phones': 'new'}, 4), None, []),
        (({'sign_in': 'off', 'phones': 'new'}, 4), ({'sign_in': 'off', 'phones': 'old'}, 2), []),
        # the library has no settings row, so it runs on the defaults: the copy's old provider does not return
        (None, ({'sign_in': {'oidc_issuer': 'https://old.example'}}, 2), [({'sign_in': {}}, 2)]),
        (None, None, []),
    ],
    ids=[
        'only the sign-in section',
        'the copy has no row',
        'nobody chose sign-in rules',
        'already the same',
        'live has no row',
        'neither has a row',
    ],
)
def test_the_live_sign_in_rules_replace_the_copys(
    monkeypatch: pytest.MonkeyPatch, live: Any, copy: Any, written: list[Any]
) -> None:
    rows = {
        name: None if row is None else SimpleNamespace(value=row[0], revision=row[1])
        for name, row in (('live', live), ('copy', copy))
    }
    sent: list[Any] = []

    class _Settings:
        NO_ROW = 0
        read_sync = staticmethod(rows.get)

        @staticmethod
        def write_sync(db: str, value: Any, *, expected_revision: int, by: str) -> None:
            assert (db, by) == ('copy', 'restore')
            sent.append((value, expected_revision))

    monkeypatch.setattr(accounts, 'settings_repo', _Settings, raising=False)

    databases: tuple[Any, Any] = ('live', 'copy')
    accounts._carry_sign_in(*databases)

    assert sent == written


def test_a_persons_key_the_library_no_longer_holds_is_revoked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held, deleted, revoked, service = (uuid.UUID(int=n) for n in (1, 2, 3, 4))
    ended: list[Any] = []

    class _Keys:
        @staticmethod
        def keys_made_for_people_and_services(db: str) -> list[Any]:
            assert db == 'copy'
            live = {'kind': 'person', 'revoked_at': None}
            return [
                [
                    {**live, 'id': held},
                    {**live, 'id': deleted},
                    {'kind': 'person', 'revoked_at': 'then', 'id': revoked},
                    {'kind': 'service', 'revoked_at': None, 'id': service},
                ]
            ]

        @staticmethod
        def keys_present(db: str, ids: list[uuid.UUID]) -> dict[uuid.UUID, None]:
            assert db == 'live'
            return {i: None for i in ids if i == held}

        @staticmethod
        def revoke_keys(_db: str, rows: list[Any]) -> None:
            ended.extend(r['b_id'] for r in rows)

    monkeypatch.setattr(accounts, 'repo', _Keys)
    databases: tuple[Any, Any] = ('live', 'copy')

    assert accounts._revoke_keys_live_lacks(*databases) == 1
    assert ended == [deleted]


@pytest.mark.parametrize('from_backup', [False, True])
def test_keys_the_library_lacks_are_revoked_on_a_used_install_only(
    monkeypatch: pytest.MonkeyPatch, from_backup: bool
) -> None:
    def people(live: Any, restored: Any, out: Any) -> dict[int, int]:
        out.from_backup = from_backup
        return {}

    asked: list[str] = []

    def narrow(*_args: Any) -> Any:
        asked.append('visibility')
        return accounts.restore_visibility.Carried()

    def revoke(*_args: Any) -> int:
        asked.append('keys')
        return 2

    monkeypatch.setattr(accounts, '_carry_people', people)
    for name in ('_carry_keys', '_carry_sign_in', '_carry_audit'):
        monkeypatch.setattr(accounts, name, lambda *a: 0)
    for name in ('advance_sequences', 'clear_auth_flows', 'clear_connect_codes'):
        monkeypatch.setattr(accounts.repo, name, lambda _s: 0)
    monkeypatch.setattr(restore_shares, 'carry_shares', lambda *a: restore_shares.SharesCarried())
    monkeypatch.setattr(accounts.restore_visibility, 'carry_visibility', narrow)
    monkeypatch.setattr(accounts, '_revoke_keys_live_lacks', revoke)
    unused: Any = object()

    out = accounts.copy_live_security_state(unused, unused)

    assert asked == ([] if from_backup else ['keys', 'visibility'])
    assert out.keys_revoked == (0 if from_backup else 2)


class _Sharing:
    """The sharing statements over dicts: one table of shares, the exit rows and the opt-outs."""

    SHARED = (SimpleNamespace(table=SimpleNamespace(name='album_shares')),)
    USER_GROUPS = SimpleNamespace(table=SimpleNamespace(name='user_groups'))

    @classmethod
    def row_pages(cls, db: Any, shared: Any) -> list[Any]:
        if shared is cls.USER_GROUPS:
            return []
        return [[{'key': k, 'wire': w} for w, k in db.shares.items()]]

    @staticmethod
    def live_rows(db: Any, _shared: Any, wires: Any) -> dict[Any, dict[str, Any]]:
        return {w: {} for w in wires if w in db.shares}

    @staticmethod
    def wires_present(db: Any, _shared: Any, wires: Any) -> set[Any]:
        return {w for w in wires if w in db.shares}

    @staticmethod
    def delete_rows(db: Any, _shared: Any, keys: Any) -> None:
        db.shares = {w: k for w, k in db.shares.items() if k not in keys}

    @staticmethod
    def set_limits(_db: Any, _shared: Any, rows: Any) -> None:
        assert rows == []

    @staticmethod
    def exit_pages(db: Any) -> list[Any]:
        return [[{'share_id': s, 'user_key': u} for s, u in sorted(db.exits)]]

    @staticmethod
    def add_exits(db: Any, rows: Any) -> None:
        db.exits |= {(r['share_id'], r['user_key']) for r in rows}

    @staticmethod
    def optout_pages(db: Any) -> list[Any]:
        return [[dict(r) for r in db.optouts]]

    @staticmethod
    def add_optouts(db: Any, rows: Any) -> None:
        db.optouts += [r for r in rows if r not in db.optouts]

    @staticmethod
    def source_grant_pages(_db: Any) -> list[Any]:
        return []

    model_share_pages = calendar_secret_pages = source_grant_pages


def test_an_ended_share_is_deleted_and_exits_and_opt_outs_are_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(restore_shares, 'repo', _Sharing)
    kept, ended = uuid.UUID(int=1), uuid.UUID(int=2)
    optout = {'project_id': uuid.UUID(int=3), 'entity_id': uuid.UUID(int=4)}
    live: Any = SimpleNamespace(shares={kept: 1}, exits={(kept, 7)}, optouts=[optout])
    copy: Any = SimpleNamespace(shares={kept: 1, ended: 2}, exits=set(), optouts=[])

    done = restore_shares.carry_shares(live, copy, {7: 3}, None)

    assert copy.shares == {kept: 1}
    assert done.ended == 1
    assert copy.exits == {(kept, 3)}
    assert copy.optouts == [optout]


def test_comments_and_likes_are_narrowed_like_the_other_shared_rows() -> None:
    assert 'share_activity' in {shared.table.name for shared in backup_shares.SHARED}


class _Session:
    """A session that only says which database it is on."""

    def __init__(self, engine: Any) -> None:
        self.name = engine.name

    def __enter__(self) -> _Session:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def begin(self) -> Any:
        return nullcontext()

    def connection(self, **_kwargs: Any) -> None:
        return None


def test_the_undo_carries_the_current_library_onto_the_kept_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    carried: list[Any] = []

    def engine(_settings: Any, name: str, **_kwargs: Any) -> Any:
        return SimpleNamespace(name=name, dispose=lambda: None)

    def copy(live: Any, restored: Any, *, since_the_dump: Any) -> Any:
        carried.append((live.name, restored.name, since_the_dump))
        return accounts.AccountsCarried()

    monkeypatch.setattr(finish.swap, 'super_engine', engine)
    monkeypatch.setattr(finish, 'Session', _Session)
    monkeypatch.setattr(accounts, 'copy_live_security_state', copy)
    monkeypatch.setattr(runs_repo, 'copy_targets', lambda *_a: None)
    monkeypatch.setattr(runs_repo, 'insert_restore_running', lambda *_a, **_k: True)
    requeued: list[tuple[str, dt.datetime]] = []
    monkeypatch.setattr(finish.swap, 'requeue_drained', lambda s, at: requeued.append((s.name, at)))
    since = {'partner_shares': [str(SINCE_ID)]}
    request = finish.UndoRequest(
        run_id=uuid.uuid4(),
        kept=finish.Kept(
            name='op_before',
            target_id=uuid.uuid4(),
            restored_at=RESTORED_AT,
            since_the_dump=since,
        ),
        live=LIVE,
        stamp=STAMP,
        live_targets=(),
    )
    live = object.__new__(finish._LiveDeps)  # no cluster engine: only the seed is exercised
    monkeypatch.setattr(live, 'settings', SimpleNamespace(name=LIVE), raising=False)
    live.seed_undo(request)
    assert carried == [(LIVE, 'op_before', since)]
    # the jobs the restore's drain paused are in the kept library, which comes back
    assert requeued == [('op_before', RESTORED_AT)]


class _Context:
    @asynccontextmanager
    async def session(self) -> Any:
        yield None


def test_the_undo_reads_what_the_restore_left_out_of_its_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    since = {'share_links': [str(SINCE_ID)]}
    target_id = uuid.uuid4()

    async def newest(_session: Any) -> Any:
        return SimpleNamespace(
            kind='restore',
            target_id=target_id,
            started_at=RESTORED_AT,
            detail={
                'kept_database': {'name': 'op_before'},
                'accounts': {'shares_since_the_dump': since},
            },
        )

    monkeypatch.setattr(runs_repo, 'newest_restore_step', newest)
    monkeypatch.setattr(finish, '_on_server', lambda *_a: True)
    context: Any = _Context()  # only its session is read
    kept = asyncio.run(finish._kept(context, DatabaseSettings.from_env()))
    assert kept == finish.Kept(
        name='op_before', target_id=target_id, restored_at=RESTORED_AT, since_the_dump=since
    )


def test_an_undo_whose_send_fails_leaves_the_journal_for_the_tick(state_file: Path) -> None:
    def send(_run_id: str) -> None:
        raise task_queue.QueueUnavailableError('the broker refused')

    deps = finish.FinishDeps(
        drain=lambda _paused: None,
        resume=lambda _paused: None,
        open_kept=lambda _n: None,
        seed_undo=lambda _r: None,
        send_swap=send,
        drop_kept=lambda _n: None,
    )
    request = finish.UndoRequest(
        run_id=uuid.uuid4(),
        kept=finish.Kept(name='op_before', target_id=uuid.uuid4(), restored_at=RESTORED_AT),
        live=LIVE,
        stamp=STAMP,
        live_targets=(),
    )
    journal = finish.undo(request, deps)
    held = maintenance_state.load(state_file)
    assert held is not None
    assert held.journal is not None
    assert held.journal.run_id == journal.run_id == str(request.run_id)


# --- against PostgreSQL (pending the wave run) -------------------------------------------------------------


def _used_owner(live: Any) -> int:
    key = owner_key(live)
    live.execute(
        "UPDATE users SET state = 'active', password_hash = 'old', password_changed_at = now() "
        'WHERE user_key = %s',
        (key,),
    )
    return key


def _one(conn: Any, statement: str, *params: Any) -> Any:
    return conn.execute(statement, params).fetchone()[0]


def _hide_album(conn: Any, project: uuid.UUID, album: int) -> None:
    """What deleting an album leaves: the album hidden, its share rows still there."""
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at, hidden) '
        "VALUES (%s, %s, 'album', 'active', 0, now(), true)",
        (album, project),
    )


def _count(pair: Pair, table: str, column: str, value: Any) -> int:
    return pair.restored(f'SELECT count(*) FROM {table} WHERE {column} = %s', value)[0][0]  # nosec B608


@pytest.mark.db
def test_what_was_ended_since_the_dump_grants_nothing_after_the_prepare(pair: Pair) -> None:
    with _as(pair, pair.live_name) as live:
        _used_owner(live)
        lib = library(live, 'ended')
        stopped = library(live, 'stopped')
        deleted = library(live, 'album-deleted')
        friend, member, partnered = person(live), person(live), person(live)
        friend_grant = grant(live, lib, user=friend)
        team = group(live, lib.owner)
        group_member(live, team, member)
        grant(live, lib, group_key=team)
        dropped_team = group(live, lib.owner)
        dropped_grant = grant(live, lib, group_key=dropped_team)
        revoked = link(live, lib, target='album')
        stopped_link = link(live, stopped, target='album')
        deleted_link = link(live, deleted, target='album')
        partnership = partner(live, lib, partnered)
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        live.execute('UPDATE share_links SET revoked_at = now() WHERE link_key = %s', (revoked,))
        live.execute('DELETE FROM partner_shares WHERE partner_key = %s', (partnership,))
        live.execute('DELETE FROM share_grants WHERE grant_key = %s', (friend_grant,))
        live.execute('DELETE FROM user_group_members WHERE group_key = %s', (team,))
        live.execute('DELETE FROM user_groups WHERE group_key = %s', (dropped_team,))
        live.execute('DELETE FROM album_shares WHERE share_key = %s', (stopped.share,))
        _hide_album(live, deleted.project, deleted.album)
    pair.carry()

    assert pair.restored(
        'SELECT revoked_at IS NOT NULL FROM share_links WHERE link_key = %s', revoked
    ) == [(True,)]
    assert _count(pair, 'partner_shares', 'partner_key', partnership) == 0
    assert _count(pair, 'share_grants', 'grant_key', friend_grant) == 0
    assert _count(pair, 'share_grants', 'grant_key', dropped_grant) == 0
    assert _count(pair, 'user_group_members', 'group_key', team) == 0
    assert _count(pair, 'user_groups', 'group_key', dropped_team) == 0
    for share, gone_link in ((stopped.share, stopped_link), (deleted.share, deleted_link)):
        assert _count(pair, 'album_shares', 'share_key', share) == 0
        assert _count(pair, 'share_links', 'link_key', gone_link) == 0


@pytest.mark.db
def test_a_limit_tightened_since_the_dump_is_the_restored_limit(pair: Pair) -> None:
    with _as(pair, pair.live_name) as live:
        _used_owner(live)
        lib = library(live, 'limits')
        friend, partnered = person(live), person(live)
        friend_grant = grant(live, lib, user=friend, role='editor')
        held = link(live, lib)
        partnership = partner(live, lib, partnered)
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        live.execute(
            "UPDATE share_links SET password_hash = 'new', password_changed_at = now(), "
            "expires_at = now() + interval '1 hour', details = 'strip', allow_download = false "
            'WHERE link_key = %s',
            (held,),
        )
        live.execute(
            "UPDATE album_shares SET details = 'drop', allow_download = false, "
            'comments_enabled = false WHERE share_key = %s',
            (lib.share,),
        )
        live.execute(
            "UPDATE share_grants SET role = 'viewer' WHERE grant_key = %s", (friend_grant,)
        )
        live.execute(
            "UPDATE partner_shares SET details = 'coarse', allow_download = false "
            'WHERE partner_key = %s',
            (partnership,),
        )
    pair.carry()

    for columns, table, column, key in (
        ('password_hash, expires_at, details, allow_download', 'share_links', 'link_key', held),
        ('details, allow_download, comments_enabled', 'album_shares', 'share_key', lib.share),
        ('role', 'share_grants', 'grant_key', friend_grant),
        ('details, allow_download', 'partner_shares', 'partner_key', partnership),
    ):
        statement = f'SELECT {columns} FROM {table} WHERE {column} = %s'  # nosec B608
        assert pair.restored(statement, key) == pair.live(statement, key), statement


@pytest.mark.db
def test_nothing_made_since_the_dump_is_invented_but_its_restrictions_are_kept(
    pair: Pair,
) -> None:
    with _as(pair, pair.live_name) as live:
        _used_owner(live)
        lib = library(live, 'since')
        leaver = person(live)
        team = group(live, lib.owner)
        group_member(live, team, leaver)
        grant(live, lib, group_key=team)
        hidden_person = entity(live, lib.project, 'person')
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        newcomer = person(live)
        new_link = link(live, lib)
        new_grant = grant(live, lib, user=newcomer)
        new_partner = partner(live, lib, newcomer)
        group_member(live, team, newcomer)
        live.execute(
            'INSERT INTO share_grant_exits (share_key, user_key, project_id) VALUES (%s, %s, %s)',
            (lib.share, leaver, lib.project),
        )
        live.execute(
            'INSERT INTO person_share_optouts (project_id, person_entity_key) VALUES (%s, %s)',
            (lib.project, hidden_person),
        )
        new_link_id = _one(live, 'SELECT link_id FROM share_links WHERE link_key = %s', new_link)
    carried = pair.carry()

    assert _count(pair, 'share_links', 'link_key', new_link) == 0
    assert _count(pair, 'share_grants', 'grant_key', new_grant) == 0
    assert _count(pair, 'partner_shares', 'partner_key', new_partner) == 0
    assert _count(pair, 'user_group_members', 'group_key', team) == 1
    assert _count(pair, 'share_grant_exits', 'share_key', lib.share) == 1
    assert _count(pair, 'person_share_optouts', 'person_entity_key', hidden_person) == 1
    since = carried.as_detail()['shares_since_the_dump']
    assert since['share_links'] == [str(new_link_id)]
    assert len(since['user_group_members']) == 1


@pytest.mark.db
def test_an_empty_new_install_keeps_the_backups_shares(pair: Pair) -> None:
    pair.snapshot()
    with _as(pair, pair.restored_name) as restored:
        lib = library(restored, 'fresh')
        partnership = partner(restored, lib, person(restored))
        held = link(restored, lib, target='album')
    carried = pair.carry()
    assert carried.from_backup
    assert _count(pair, 'album_shares', 'share_key', lib.share) == 1
    assert _count(pair, 'partner_shares', 'partner_key', partnership) == 1
    assert _count(pair, 'share_links', 'link_key', held) == 1


@pytest.mark.db
def test_the_undo_ends_what_was_ended_after_the_restore_and_nothing_else(pair: Pair) -> None:
    with _as(pair, pair.live_name) as live:
        _used_owner(live)
        lib = library(live, 'undo')
        kept_link = link(live, lib)
        later_link = link(live, lib)
        partnership = partner(live, lib, person(live))
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        # made since the dump: the restored copy lacks it, and nobody ever ended it
        since_link = link(live, lib)
    carried = pair.carry()
    with _as(pair, pair.restored_name) as current:
        current.execute(
            'UPDATE share_links SET revoked_at = now() WHERE link_key = %s', (later_link,)
        )
        current.execute('DELETE FROM partner_shares WHERE partner_key = %s', (partnership,))
    pair.carry_back(carried.as_detail()['shares_since_the_dump'])

    states = dict(
        pair.live(
            'SELECT link_key, revoked_at IS NOT NULL FROM share_links WHERE link_key = ANY(%s)',
            [kept_link, later_link, since_link],
        )
    )
    assert states == {kept_link: False, later_link: True, since_link: False}
    assert pair.live('SELECT count(*) FROM partner_shares WHERE partner_key = %s', partnership) == [
        (0,)
    ]


def _model(conn: Any, project: uuid.UUID) -> uuid.UUID:
    return _one(
        conn,
        'INSERT INTO models (project_id, name, version, origin, family, task, labels, '
        "artifact_storage_key, created_by) VALUES (%s, %s, 1, 'trained', 'yolo', 'detect', "
        "ARRAY['car'], 'models/plan', 'test') RETURNING id",
        project,
        uuid.uuid4().hex,
    )


def _share_model(conn: Any, model: uuid.UUID, consumer: uuid.UUID) -> None:
    conn.execute(
        "INSERT INTO model_shares (model_id, consumer_project_id, created_by) VALUES (%s, %s, 'test')",
        (model, consumer),
    )


def _root(conn: Any, user: int, name: str) -> None:
    conn.execute(
        'INSERT INTO user_source_roots (user_key, root_name) VALUES (%s, %s)', (user, name)
    )


def _calendar(conn: Any, project: uuid.UUID) -> int:
    return _one(
        conn,
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status, '
        "secret_ciphertext, secret_key_id) VALUES (%s, 'caldav', 'a', 'active', 'old'::bytea, 'k') "
        'RETURNING account_key',
        project,
    )


def _connect_code(conn: Any, project: uuid.UUID, user: int) -> None:
    conn.execute(
        'INSERT INTO phone_connect_codes (code_sha256, user_key, project_id, device_name, platform, '
        "challenge, state, expires_at) VALUES (sha256('code'::bytea), %s, %s, 'Phone', 'ios', %s, 's', "
        "now() + interval '5 minutes')",
        (user, project, 'x' * 43),
    )


@pytest.mark.db
def test_the_other_grants_removed_since_the_dump_stay_removed_and_the_undo_keeps_new_ones(
    pair: Pair,
) -> None:
    with _as(pair, pair.live_name) as live:
        owner = _used_owner(live)
        lib, other, third = (library(live, name) for name in ('grants', 'consumer', 'later'))
        model = _model(live, lib.project)
        _share_model(live, model, other.project)
        _root(live, owner, 'photos')
        _root(live, owner, 'removed')
        disconnected = _calendar(live, lib.project)
        changed = _calendar(live, lib.project)
        _connect_code(live, lib.project, owner)
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        live.execute('DELETE FROM model_shares WHERE model_id = %s', (model,))
        _share_model(live, model, third.project)
        live.execute("DELETE FROM user_source_roots WHERE root_name = 'removed'")
        _root(live, owner, 'since')
        live.execute(
            "UPDATE calendar_accounts SET secret_ciphertext = NULL, secret_key_id = NULL, status = 'disabled' "
            'WHERE account_key = %s',
            (disconnected,),
        )
        live.execute(
            "UPDATE calendar_accounts SET secret_ciphertext = 'new'::bytea WHERE account_key = %s",
            (changed,),
        )
    carried = pair.carry()

    roots = 'SELECT root_name FROM user_source_roots ORDER BY root_name'
    consumers = 'SELECT consumer_project_id FROM model_shares'
    secrets = (
        'SELECT account_key, secret_ciphertext, status FROM calendar_accounts ORDER BY account_key'
    )
    assert pair.restored(roots) == [('photos',)]
    assert pair.restored(consumers) == []
    assert pair.restored(secrets) == [(disconnected, None, 'disabled'), (changed, b'new', 'active')]
    assert pair.restored('SELECT count(*) FROM phone_connect_codes') == [(0,)]

    pair.carry_back(carried.as_detail()['shares_since_the_dump'])

    assert pair.live(roots) == [('photos',), ('since',)]
    assert pair.live(consumers) == [(third.project,)]
    assert pair.live(secrets) == [(disconnected, None, 'disabled'), (changed, b'new', 'active')]


@pytest.mark.db
def test_sign_in_rules_changed_since_the_dump_stay_changed(pair: Pair) -> None:
    with _as(pair, pair.live_name) as live:
        _used_owner(live)
        live.execute(
            """INSERT INTO deployment_settings (key, value, updated_by) VALUES ('server_settings',
            '{"sign_in": {"password_sign_in": true}, "exports": {}}', 'test')"""
        )
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        live.execute(
            """UPDATE deployment_settings SET value = '{"sign_in": {"password_sign_in": false}}' """
            "WHERE key = 'server_settings'"
        )
    pair.carry()

    read = "SELECT value FROM deployment_settings WHERE key = 'server_settings'"
    assert pair.restored(read) == [({'sign_in': {'password_sign_in': False}, 'exports': {}},)]


@pytest.fixture
def pair_env(pair: Pair, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[PgDatabase]:
    """This process's settings pointed at the pair's cluster, for the undo's own engines."""
    yield from point_settings_at(pair.pg, monkeypatch, tmp_path)


@pytest.mark.db
def test_a_password_changed_and_a_key_revoked_after_a_restore_stay_so_after_its_undo(
    pair: Pair, pair_env: PgDatabase
) -> None:
    """The wired undo: ``pair.restored_name`` stands for the database kept from before the restore."""
    with _as(pair, pair.live_name) as live:
        owner = _used_owner(live)
        key = api_key(live, owner)
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        live.execute("UPDATE users SET password_hash = 'new' WHERE user_key = %s", (owner,))
        live.execute('UPDATE api_keys SET revoked_at = now() WHERE key_key = %s', (key,))
    request = finish.UndoRequest(
        run_id=uuid.uuid4(),
        kept=finish.Kept(
            name=pair.restored_name, target_id=TARGET.target_id, restored_at=RESTORED_AT
        ),
        live=pair.live_name,
        stamp=STAMP,
        live_targets=(restore.target_document(TARGET),),
    )
    finish._LiveDeps(pair_env.settings).seed_undo(request)
    assert pair.restored('SELECT password_hash FROM users WHERE user_key = %s', owner) == [('new',)]
    assert pair.restored('SELECT revoked_at IS NOT NULL FROM api_keys WHERE key_key = %s', key) == [
        (True,)
    ]
