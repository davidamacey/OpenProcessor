"""Sharing across a restore and its undo: nothing ended since comes back.

Offline: the rules (which restored rows go, which take the live limits), what the undo carries and in which
direction, and a send that fails. Against PostgreSQL (``-m db``, pending the wave run): the two databases of
``test_restore_accounts``.
"""

from __future__ import annotations

import asyncio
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
from src.db.repos import backup_runs as runs_repo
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
    removed = restore_shares.plan_members(restored, live, {7: 1}, {(str(LINK_ID), 8)})
    assert removed == [{'b_group': 4, 'b_user': 2}]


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
    monkeypatch.setattr(restore_shares, 'carry_shares', shares)
    since = {'share_links': [str(SINCE_ID)]}
    unused: Any = object()  # the carried steps are replaced
    out = accounts.copy_live_security_state(unused, unused, since_the_dump=since)
    assert called == ([] if from_backup else [({1: 2}, since)])
    assert out.as_detail()['shares_ended'] == (0 if from_backup else 3)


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
    since = {'partner_shares': [str(SINCE_ID)]}
    request = finish.UndoRequest(
        run_id=uuid.uuid4(),
        kept=finish.Kept(name='op_before', target_id=uuid.uuid4(), since_the_dump=since),
        live=LIVE,
        stamp=STAMP,
        live_targets=(),
    )
    live = object.__new__(finish._LiveDeps)  # no cluster engine: only the seed is exercised
    monkeypatch.setattr(live, 'settings', SimpleNamespace(name=LIVE), raising=False)
    live.seed_undo(request)
    assert carried == [(LIVE, 'op_before', since)]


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
            detail={
                'kept_database': {'name': 'op_before'},
                'accounts': {'shares_since_the_dump': since},
            },
        )

    monkeypatch.setattr(runs_repo, 'newest_restore_step', newest)
    monkeypatch.setattr(finish, '_on_server', lambda *_a: True)
    context: Any = _Context()  # only its session is read
    kept = asyncio.run(finish._kept(context, DatabaseSettings.from_env()))
    assert kept == finish.Kept(name='op_before', target_id=target_id, since_the_dump=since)


def test_an_undo_whose_send_fails_leaves_the_journal_for_the_tick(state_file: Path) -> None:
    def send(_run_id: str) -> None:
        raise task_queue.QueueUnavailableError('the broker refused')

    deps = finish.FinishDeps(
        open_kept=lambda _n: None,
        seed_undo=lambda _r: None,
        send_swap=send,
        drop_kept=lambda _n: None,
    )
    request = finish.UndoRequest(
        run_id=uuid.uuid4(),
        kept=finish.Kept(name='op_before', target_id=uuid.uuid4()),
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
        kept=finish.Kept(name=pair.restored_name, target_id=TARGET.target_id),
        live=pair.live_name,
        stamp=STAMP,
        live_targets=(restore.target_document(TARGET),),
    )
    finish._LiveDeps(pair_env.settings).seed_undo(request)
    assert pair.restored('SELECT password_hash FROM users WHERE user_key = %s', owner) == [('new',)]
    assert pair.restored('SELECT revoked_at IS NOT NULL FROM api_keys WHERE key_key = %s', key) == [
        (True,)
    ]
