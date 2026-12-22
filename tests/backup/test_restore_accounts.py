"""Accounts across a restore (chapter 13, lane L-BR): the rules offline, the two databases on PostgreSQL.

Offline: the plans (who is matched, what each side's row becomes, which keys are revoked, added or dropped, which
audit rows are appended) and the order of the post-restore step. Against PostgreSQL (``-m db``, pending the wave
run): two databases of one cluster, the second a copy of the first at "the dump", then the first changed.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _accounts_rows import api_key, owner_key, passkey, person, session
from fixtures.job_rows import make_project
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backup.test_post_restore import KEPT, RUN_ID, RecordingSession
from src.db.repos import backup_accounts as repo, backup_runs as runs_repo
from src.services.backup import post_restore, restore_accounts as accounts


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.postgres import PgDatabase

NOW = dt.datetime(2026, 12, 4, 9, 0, tzinfo=dt.UTC)
OWNER_ID = uuid.UUID('00000000-0000-7000-8000-000000000001')
OTHER_ID = uuid.UUID('00000000-0000-7000-8000-000000000002')
THIRD_ID = uuid.UUID('00000000-0000-7000-8000-000000000003')
FOURTH_ID = uuid.UUID('00000000-0000-7000-8000-000000000004')
STAMP = '20261201030000'


def _live_person(key: int, pid: uuid.UUID, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'user_key': key,
        'id': pid,
        'is_owner': False,
        'created_by_user_key': None,
        'display_name': '',
        'created_at': NOW,
        'updated_at': NOW,
    }
    row.update(dict.fromkeys(accounts.LIVE_WINS))
    row.update(role='user', state='active', require_passkey=False)
    row.update(over)
    return row


def _backup_person(key: int, pid: uuid.UUID, *, owner: bool = False) -> dict[str, Any]:
    return {
        'user_key': key,
        'id': pid,
        'is_owner': owner,
        'state': 'pending' if owner else 'active',
    }


def _key(pid: uuid.UUID, user: int | None, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'key_key': 9,
        'id': pid,
        'kind': 'person',
        'user_key': user,
        'service_name': None,
        'job_id': None,
        'project_id': None,
        'revoked_at': None,
    }
    row.update(over)
    return row


# --- the rules, with no database -----------------------------------------------------------------------------


def test_a_person_the_backup_holds_takes_the_live_credentials_onto_the_backups_key() -> None:
    live = [_live_person(7, OTHER_ID, password_hash='new-hash', state='disabled', role='admin')]
    plan = accounts.plan_people(live, [_backup_person(3, OTHER_ID)], owner_used=True)
    [update] = plan.updates
    assert update['b_key'] == 3
    assert (update['password_hash'], update['state'], update['role']) == (
        'new-hash',
        'disabled',
        'admin',
    )
    assert plan.key_map == {7: 3}
    assert plan.wins == [7]
    assert not plan.inserts


def test_a_person_only_the_live_database_holds_is_added_without_a_key_and_a_creator() -> None:
    live = [_live_person(9, THIRD_ID, created_by_user_key=1)]
    plan = accounts.plan_people(live, [], owner_used=True)
    [insert] = plan.inserts
    assert 'user_key' not in insert
    assert 'created_by_user_key' not in insert
    assert insert['id'] == THIRD_ID
    assert plan.insert_live_keys == {THIRD_ID: 9}


def test_a_person_only_the_backup_holds_is_disabled_but_never_the_owner() -> None:
    restored = [
        _backup_person(1, OWNER_ID, owner=True),
        _backup_person(2, OTHER_ID),
    ]
    live = [
        _live_person(1, OWNER_ID, is_owner=True, role='admin', state='active', password_hash='h')
    ]
    plan = accounts.plan_people(live, restored, owner_used=True)
    assert plan.disable == [2]
    assert not plan.from_backup


def test_a_live_owner_nobody_used_is_replaced_by_the_backups_owner_and_the_backups_people_stay() -> (
    None
):
    """Finding B5: a fresh install's seed owner has a different id and no credentials; it must not win."""
    live = [_live_person(1, OWNER_ID, is_owner=True, role='admin', state='pending')]
    restored = [_backup_person(1, THIRD_ID, owner=True), _backup_person(2, OTHER_ID)]
    plan = accounts.plan_people(live, restored, owner_used=False)
    assert plan.from_backup
    assert plan.updates == []
    assert plan.disable == []
    assert plan.key_map == {1: 1}
    assert plan.wins == []


def test_a_used_live_owner_with_another_id_is_the_backups_owner_and_keeps_its_own_id() -> None:
    """A dump from before the accounts (the migration made another owner row on restore) onto a used owner."""
    live = [_live_person(4, OWNER_ID, is_owner=True, role='admin', password_hash='live')]
    plan = accounts.plan_people(live, [_backup_person(1, THIRD_ID, owner=True)], owner_used=True)
    [update] = plan.updates
    assert (update['b_key'], update['id'], update['password_hash']) == (1, OWNER_ID, 'live')
    assert plan.key_map == {4: 1}
    assert not plan.inserts


def test_a_key_revoked_live_is_revoked_once_and_a_revoked_one_is_left_alone() -> None:
    gone = dt.datetime(2026, 12, 3, tzinfo=dt.UTC)
    live = [_key(OWNER_ID, 5, revoked_at=gone), _key(OTHER_ID, 5, revoked_at=gone)]
    known = {OWNER_ID: None, OTHER_ID: NOW}
    plan = accounts.plan_keys(live, known, {5: 1}, set())
    assert plan.revocations == [{'b_id': OWNER_ID, 'at': gone}]
    assert plan.inserts == []


def test_a_key_made_since_is_added_on_the_backups_person_key() -> None:
    plan = accounts.plan_keys(
        [_key(THIRD_ID, 5), _key(FOURTH_ID, None, kind='service')], {}, {5: 1}, set()
    )
    by_id = {r['id']: r for r in plan.inserts}
    assert by_id[THIRD_ID]['user_key'] == 1
    assert by_id[FOURTH_ID]['user_key'] is None
    assert all('key_key' not in r for r in plan.inserts)


def test_a_key_limited_to_a_library_the_backup_lacks_is_dropped_not_widened() -> None:
    gone = uuid.uuid4()
    live = [
        _key(THIRD_ID, 5, project_id=gone),
        _key(FOURTH_ID, 5, project_id=OTHER_ID),
        _key(OWNER_ID, 99),
    ]
    plan = accounts.plan_keys(live, {}, {5: 1}, {OTHER_ID})
    assert [r['id'] for r in plan.inserts] == [FOURTH_ID]
    assert plan.dropped == 2


def test_an_audit_row_the_backup_lacks_is_appended_with_the_backups_keys_and_no_event_key() -> None:
    page = [
        {'event_key': 5, 'id': OWNER_ID, 'actor_user_key': 7, 'subject_user_key': None},
        {'event_key': 6, 'id': OTHER_ID, 'actor_user_key': 7, 'subject_user_key': 7},
    ]
    rows = accounts.audit_rows_to_append(page, {OWNER_ID}, {7: 2})
    assert rows == [{'id': OTHER_ID, 'actor_user_key': 2, 'subject_user_key': 2}]


def test_every_identity_sequence_the_step_raises_is_a_table_that_has_one() -> None:
    for table, column in repo.SEQUENCES:
        statement = repo._SEQUENCE_SQL.format(table=table, column=column)
        assert f"pg_get_serial_sequence('{table}', '{column}')" in statement
        assert 'pg_sequence_last_value' in statement


def test_the_two_revocations_ask_what_their_partial_indexes_hold() -> None:
    assert 'revoked_at IS NULL' in str(repo.REVOKE_SESSIONS_SQL)
    assert 'job_id IS NOT NULL AND' in str(repo.REVOKE_JOB_KEYS_SQL)
    assert 'revoked_at IS NULL' in str(repo.REVOKE_JOB_KEYS_SQL)


class _Counting(RecordingSession):
    def __init__(self, sessions: int) -> None:
        super().__init__()
        self.sessions = sessions

    def position(self, statement: Any) -> int:
        return next(i for i, (s, _p) in enumerate(self.statements) if s == str(statement))

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        result = super().execute(statement, params)
        if statement is repo.REVOKE_SESSIONS_SQL:
            result.rowcount = self.sessions
        return result


def test_the_sessions_end_after_the_events_are_emptied_and_before_the_restore_row_closes() -> None:
    fake = _Counting(sessions=3)
    post_restore.settle(fake, RUN_ID, KEPT)
    ended = fake.position(repo.REVOKE_SESSIONS_SQL)
    assert fake.index(runs_repo.TRUNCATE_EVENTS_SQL) < ended
    assert (
        ended < fake.position(repo.REVOKE_JOB_KEYS_SQL) < fake.index(runs_repo.FINISH_RESTORE_SQL)
    )


def test_one_audit_row_records_the_sessions_a_restore_ended_and_none_when_none_were_left() -> None:
    some = _Counting(sessions=2)
    assert accounts.end_sessions(some, RUN_ID) == 2
    inserts = [s for s, _p in some.statements if s.startswith('INSERT INTO audit_events')]
    assert len(inserts) == 1
    none = _Counting(sessions=0)
    assert accounts.end_sessions(none, RUN_ID) == 0
    assert not [s for s, _p in none.statements if s.startswith('INSERT INTO audit_events')]


def test_the_summary_says_where_the_accounts_came_from() -> None:
    assert accounts.AccountsCarried(from_backup=True).as_detail()['summary'] == (
        'accounts taken from the backup'
    )
    assert 'kept as they are now' in accounts.AccountsCarried().as_detail()['summary']


# --- against PostgreSQL (pending the wave run) -------------------------------------------------------------


class Pair:
    """The live database and the restored one beside it, a copy of the live one at ``snapshot()``."""

    def __init__(self, pg: PgDatabase) -> None:
        self.pg = pg
        self.live_name = pg.settings.name
        self.restored_name = f'{self.live_name}_restore_{STAMP}'

    def live(self, statement: str, *params: Any) -> list[tuple[Any, ...]]:
        return self._run(self.live_name, statement, params)

    def restored(self, statement: str, *params: Any) -> list[tuple[Any, ...]]:
        return self._run(self.restored_name, statement, params)

    def _run(self, name: str, statement: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        with psycopg.connect(self.pg.server.conninfo(name), autocommit=True) as conn:
            cursor = conn.execute(statement, params)
            return cursor.fetchall() if cursor.description else []

    def snapshot(self) -> None:
        with psycopg.connect(self.pg.server.conninfo(), autocommit=True) as conn:
            conn.execute(
                f'CREATE DATABASE "{self.restored_name}" TEMPLATE "{self.live_name}"'  # nosec B608
            )

    def carry(self) -> accounts.AccountsCarried:
        """The restore's prepare: the live database onto the restored one."""
        return self._carry(self.live_name, self.restored_name, None)

    def carry_back(self, since_the_dump: dict[str, Any]) -> accounts.AccountsCarried:
        """The undo's seed: the restored database (current by now) onto the live one (kept from before)."""
        return self._carry(self.restored_name, self.live_name, since_the_dump)

    def _carry(
        self, source: str, onto: str, since_the_dump: dict[str, Any] | None
    ) -> accounts.AccountsCarried:
        source_engine = create_engine(self.pg.url('super').set(database=source))
        onto_engine = create_engine(self.pg.url('super').set(database=onto))
        try:
            with (
                Session(source_engine) as live,
                Session(onto_engine) as restored,
                restored.begin(),
            ):
                return accounts.copy_live_security_state(
                    live, restored, since_the_dump=since_the_dump
                )
        finally:
            source_engine.dispose()
            onto_engine.dispose()

    def end_sessions(self) -> int:
        engine = create_engine(self.pg.url('super').set(database=self.restored_name))
        try:
            with Session(engine) as restored, restored.begin():
                return accounts.end_sessions(restored, RUN_ID)
        finally:
            engine.dispose()

    def drop(self) -> None:
        with psycopg.connect(self.pg.server.conninfo(), autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{self.restored_name}" WITH (FORCE)')  # nosec B608


@pytest.fixture
def pair(pg_own: PgDatabase) -> Iterator[Pair]:
    both = Pair(pg_own)
    try:
        yield both
    finally:
        both.drop()


def _as(pair: Pair, name: str) -> Any:
    return psycopg.connect(pair.pg.server.conninfo(name), autocommit=True)


def _owner(pair: Pair) -> int:
    with _as(pair, pair.live_name) as conn:
        return owner_key(conn)


@pytest.mark.db
def test_what_changed_since_the_dump_stays_and_the_audit_rows_since_are_kept(pair: Pair) -> None:
    a = _owner(pair)
    with _as(pair, pair.live_name) as live:
        live.execute(
            "UPDATE users SET state = 'active', password_hash = 'old', password_changed_at = now() "
            'WHERE user_key = %s',
            (a,),
        )
        old_key = api_key(live, a)
        passkey(live, a)
        b = person(live)
        live.execute(
            "INSERT INTO audit_events (kind, outcome, subject_user_key) VALUES ('sign_in', 'ok', %s)",
            (a,),
        )
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        live.execute("UPDATE users SET password_hash = 'new' WHERE user_key = %s", (a,))
        live.execute('UPDATE api_keys SET revoked_at = now() WHERE key_key = %s', (old_key,))
        passkey(live, a)
        live.execute(
            "UPDATE users SET state = 'disabled', disabled_at = now() WHERE user_key = %s", (b,)
        )
        since = live.execute(
            "INSERT INTO audit_events (kind, outcome, subject_user_key) VALUES ('password_changed', 'ok', %s) "
            'RETURNING id',
            (a,),
        ).fetchone()[0]
        new_key_id = live.execute(
            'SELECT id FROM api_keys WHERE key_key = %s', (api_key(live, a),)
        ).fetchone()[0]
        c = person(live, state='pending')
        c_id = live.execute('SELECT id FROM users WHERE user_key = %s', (c,)).fetchone()[0]
    carried = pair.carry()

    assert pair.restored('SELECT password_hash FROM users WHERE user_key = %s', a) == [('new',)]
    assert pair.restored(
        'SELECT revoked_at IS NOT NULL FROM api_keys WHERE key_key = %s', old_key
    ) == [(True,)]
    live_credentials = pair.live('SELECT credential_id FROM passkeys WHERE user_key = %s', a)
    assert sorted(
        pair.restored('SELECT credential_id FROM passkeys WHERE user_key = %s', a)
    ) == sorted(live_credentials)
    assert len(live_credentials) == 2
    assert pair.restored('SELECT state FROM users WHERE user_key = %s', b) == [('disabled',)]
    assert pair.restored('SELECT count(*) FROM audit_events WHERE id = %s', since) == [(1,)]
    assert pair.restored('SELECT count(*) FROM api_keys WHERE id = %s', new_key_id) == [(1,)]
    assert pair.restored(
        'SELECT state, (SELECT count(*) FROM project_members m WHERE m.user_key = u.user_key) '
        'FROM users u WHERE u.id = %s',
        c_id,
    ) == [('pending', 0)]
    assert pair.restored('SELECT count(*) FROM auth_flows') == [(0,)]
    assert carried.people_added == 1
    assert carried.keys_added == 1
    assert carried.keys_revoked == 1


@pytest.mark.db
def test_every_session_ends_and_job_keys_are_revoked_after_the_swap(pair: Pair) -> None:
    a = _owner(pair)
    with _as(pair, pair.live_name) as live:
        session(live, a)
        session(live, a)
        live.execute(
            'INSERT INTO api_keys (kind, user_key, job_id, name, prefix, secret_sha256, scopes, expires_at) '
            "SELECT 'job', %s, gen_random_uuid(), 'job', 'abcd1234', sha256(gen_random_uuid()::text::bytea), "
            "ARRAY['library.read'], now() + interval '1 hour'",
            (a,),
        )
    pair.snapshot()
    ended = pair.end_sessions()
    assert ended == 2
    assert pair.restored("SELECT count(*) FROM user_sessions WHERE revoked_reason = 'restore'") == [
        (2,)
    ]
    assert pair.restored('SELECT count(*) FROM user_sessions WHERE revoked_at IS NULL') == [(0,)]
    assert pair.restored(
        "SELECT count(*) FROM api_keys WHERE kind = 'job' AND revoked_at IS NULL"
    ) == [(0,)]
    [(detail,)] = pair.restored("SELECT detail FROM audit_events WHERE kind = 'session_revoked'")
    assert detail['count'] == 2
    assert pair.end_sessions() == 0
    assert pair.restored("SELECT count(*) FROM audit_events WHERE kind = 'session_revoked'") == [
        (1,)
    ]


@pytest.mark.db
def test_a_fresh_install_takes_the_backups_owner_with_the_password_and_passkey(pair: Pair) -> None:
    pair.snapshot()
    a = _owner(pair)
    pair.restored(
        "UPDATE users SET state = 'active', password_hash = 'restored', id = gen_random_uuid() WHERE user_key = %s",
        a,
    )
    with _as(pair, pair.restored_name) as restored:
        passkey(restored, a)
        other = person(restored)
    carried = pair.carry()
    assert carried.from_backup
    assert pair.restored('SELECT password_hash, state FROM users WHERE user_key = %s', a) == [
        ('restored', 'active')
    ]
    assert pair.restored('SELECT count(*) FROM passkeys WHERE user_key = %s', a) == [(1,)]
    assert pair.restored('SELECT state FROM users WHERE user_key = %s', other) == [('active',)]


@pytest.mark.db
def test_a_dump_from_before_the_accounts_onto_a_used_owner_keeps_the_live_owner(pair: Pair) -> None:
    """The restore database was migrated after the load, so it holds the migration's own pending owner row."""
    pair.snapshot()
    a = _owner(pair)
    pair.restored('UPDATE users SET id = gen_random_uuid() WHERE user_key = %s', a)
    with _as(pair, pair.live_name) as live:
        live.execute(
            "UPDATE users SET state = 'active', password_hash = 'live' WHERE user_key = %s", (a,)
        )
        passkey(live, a)
    members = pair.restored('SELECT count(*) FROM project_members')
    [(live_id,)] = pair.live('SELECT id FROM users WHERE user_key = %s', a)
    with _as(pair, pair.restored_name) as restored:
        stranger = person(restored)
    carried = pair.carry()
    assert not carried.from_backup
    assert pair.restored('SELECT password_hash, id FROM users WHERE user_key = %s', a) == [
        ('live', live_id)
    ]
    assert pair.restored('SELECT count(*) FROM passkeys WHERE user_key = %s', a) == [(1,)]
    assert pair.restored('SELECT count(*) FROM project_members') == members
    assert pair.restored('SELECT state FROM users WHERE user_key = %s', stranger) == [('disabled',)]


@pytest.mark.db
def test_a_new_person_and_a_new_key_get_keys_above_every_existing_one(pair: Pair) -> None:
    pair.snapshot()
    with _as(pair, pair.live_name) as live:
        for _ in range(3):
            person(live)
        owner = owner_key(live)
        api_key(live, owner)
    pair.carry()
    with _as(pair, pair.restored_name) as restored:
        before = restored.execute(
            'SELECT max(user_key), (SELECT max(key_key) FROM api_keys) FROM users'
        ).fetchone()
        new_person = person(restored)
        new_key = api_key(restored, owner)
    assert new_person > before[0]
    assert new_key > before[1]


@pytest.mark.db
def test_a_key_limited_to_a_library_made_since_is_dropped_and_one_to_a_kept_library_stays(
    pair: Pair,
) -> None:
    kept = make_project(pair.pg)
    pair.snapshot()
    since = make_project(pair.pg)
    a = _owner(pair)
    with _as(pair, pair.live_name) as live:
        for project in (kept, since):
            live.execute(
                'INSERT INTO api_keys (kind, user_key, project_id, name, prefix, secret_sha256, scopes) '
                "SELECT 'person', %s, %s, 'k', 'abcd1234', sha256(gen_random_uuid()::text::bytea), "
                "ARRAY['library.read']",
                (a, project),
            )
    carried = pair.carry()
    assert carried.keys_added == 1
    assert carried.keys_dropped == 1
    assert pair.restored('SELECT project_id FROM api_keys WHERE project_id IS NOT NULL') == [
        (kept,)
    ]


@pytest.mark.db
def test_nothing_of_the_libraries_changes(pair: Pair) -> None:
    make_project(pair.pg)
    pair.snapshot()
    counts = (
        'SELECT (SELECT count(*) FROM projects), (SELECT count(*) FROM project_members), '
        '(SELECT count(*) FROM photos), (SELECT count(*) FROM claims), (SELECT count(*) FROM jobs)'
    )
    before = pair.restored(counts)
    with _as(pair, pair.live_name) as live:
        person(live)
        passkey(live, owner_key(live))
    pair.carry()
    assert pair.restored(counts) == before


@pytest.mark.db
def test_the_two_revocations_use_their_partial_indexes(pair: Pair) -> None:
    from sqlalchemy.dialects import postgresql

    engine = create_engine(pair.pg.url('super'))
    try:
        with engine.connect() as conn, conn.begin() as tx:
            # the keys of a used install, rolled back: many live keys of people, none of a job; on empty tables the
            # planner has nothing to choose by between ix_api_keys_job and ix_api_keys_user_live (0097)
            conn.exec_driver_sql(
                'INSERT INTO api_keys (kind, user_key, name, prefix, secret_sha256, scopes) '
                "SELECT 'person', u.user_key, 'script', 'abcd1234', "
                "sha256(convert_to(gen_random_uuid()::text, 'UTF8')), ARRAY['library.read'] "
                'FROM users u, generate_series(1, 2000) WHERE u.is_owner'
            )
            conn.exec_driver_sql('ANALYZE api_keys')
            conn.exec_driver_sql('SET LOCAL enable_seqscan = off')
            for statement, index in (
                (repo.REVOKE_SESSIONS_SQL, 'ix_user_sessions_user_seen'),
                (repo.REVOKE_JOB_KEYS_SQL, 'ix_api_keys_job'),
            ):
                text = str(
                    statement.compile(
                        dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True}
                    )
                )
                plan = '\n'.join(r[0] for r in conn.exec_driver_sql(f'EXPLAIN {text}'))  # nosec B608
                assert index in plan, plan
            tx.rollback()
    finally:
        engine.dispose()
