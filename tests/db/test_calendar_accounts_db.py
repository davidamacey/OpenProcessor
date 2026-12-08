"""Calendar accounts against a real PostgreSQL (pending the wave run: needs the test database).

* a purge deletes the account's calendars, entries and matches through the cascading foreign keys and
  leaves another account's rows alone; a disconnect that keeps the events deletes the sealed secret and
  nothing else of the entries;
* the count a disconnect shows (``counts_of``) reads the entries by ``uq_calendar_events_source_external``
  and the matches by their entry: no sequential scan of ``calendar_events`` at 200,000 entries (10 accounts
  of 4 calendars of 5,000 entries; a purge of one account reads a tenth of the table).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain
from _library_people_seed import PeopleWorld, new_people_world
from sqlalchemy.dialects import postgresql

from src.db.repos import library_calendar as repo
from src.db.session import async_session_factory, project_tx
from src.domain.calendar_remote import RemoteCalendar
from src.services.library.calendar import (
    accounts,
    google_api,
    google_sync,
    secrets as calendar_secrets,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

REFRESH = '1//0gDB-REFRESH-CANARY'


@pytest.fixture
def w(pg) -> PeopleWorld:
    return new_people_world(pg)


@pytest.fixture
def key(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cryptography.fernet import Fernet

    (tmp_path / 'token_key').write_bytes(Fernet.generate_key() + b'\n')
    monkeypatch.setenv('OP_LIBRARY_SECRETS_DIR', str(tmp_path))


def _account(w: PeopleWorld, name: str) -> tuple[int, uuid.UUID]:
    """An account with two calendars, three entries each and one match per entry."""
    sealed = calendar_secrets.seal(REFRESH)

    async def make(session: Any) -> tuple[int, uuid.UUID]:
        row = await repo.upsert_google_account(
            session,
            w.project,
            subject=f'sub-{name}',
            display_name=name,
            ciphertext=sealed.ciphertext,
            key_id=sealed.key_id,
            scopes=['s'],
        )
        await repo.upsert_sources(
            session,
            w.project,
            row.account_key,
            [RemoteCalendar(f'{name}-{n}', f'Cal {n}', 'UTC', n == 0) for n in range(2)],
        )
        return row.account_key, row.account_id

    account_key, account_id = w.run(make)
    event = w.sql(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'event') RETURNING entity_key",
        w.project,
    )[0][0]
    w.sql(
        'INSERT INTO calendar_events (project_id, source_key, external_id, summary, time_zone, '
        "event_type, status, visibility, updated_at, start_at) SELECT %s, s.source_key, 'e' || g, 'x', "
        "'UTC', 'default', 'confirmed', 'default', now(), now() FROM calendar_sources s, "
        'generate_series(1, 3) g WHERE s.account_key = %s',
        w.project,
        account_key,
    )
    w.sql(
        'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
        "reasons, state) SELECT %s, e.calendar_event_key, %s, 0.9, '[]'::jsonb, 'suggested' "
        'FROM calendar_events e JOIN calendar_sources s ON s.source_key = e.source_key '
        'WHERE s.account_key = %s',
        w.project,
        event,
        account_key,
    )
    return account_key, account_id


def _held(w: PeopleWorld, account_key: int) -> tuple[int, int, int]:
    """(calendars, entries, matches) under an account, counted by plain joins."""
    return w.sql(
        'SELECT (SELECT count(*) FROM calendar_sources WHERE account_key = %s), '
        '(SELECT count(*) FROM calendar_events e JOIN calendar_sources s ON s.source_key = e.source_key '
        'WHERE s.account_key = %s), '
        '(SELECT count(*) FROM calendar_matches m JOIN calendar_events e '
        'ON e.calendar_event_key = m.calendar_event_key JOIN calendar_sources s '
        'ON s.source_key = e.source_key WHERE s.account_key = %s)',
        account_key,
        account_key,
        account_key,
    )[0]


def _disconnect(w: PeopleWorld, account_id: uuid.UUID, **flags: bool) -> Any:
    async def go() -> Any:
        with w.bound():
            async with async_session_factory()() as session:
                return await accounts.disconnect(
                    session,
                    w.project,
                    str(account_id),
                    **{'purge': False, 'dry_run': False, **flags},
                )

    return asyncio.run(go())


def test_a_purge_deletes_the_account_to_zero_and_leaves_the_other_account(
    w: PeopleWorld, key: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(google_api, 'revoke', lambda token: True)
    mine, mine_id = _account(w, 'anna@example.org')
    other, _ = _account(w, 'bea@example.org')
    assert _held(w, mine) == (2, 6, 6)
    done = _disconnect(w, mine_id, purge=True)
    assert (done.revoked, done.n_events_deleted, done.n_matches_deleted) == (True, 6, 6)
    assert _held(w, mine) == (0, 0, 0)
    assert w.sql('SELECT count(*) FROM calendar_accounts WHERE account_key = %s', mine)[0][0] == 0
    assert _held(w, other) == (2, 6, 6)


def test_a_disconnect_that_keeps_the_events_deletes_only_the_secret(
    w: PeopleWorld, key: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    revoked: list[str] = []

    def revoke(token: str) -> bool:
        revoked.append(token)
        return True

    monkeypatch.setattr(google_api, 'revoke', revoke)
    mine, mine_id = _account(w, 'anna@example.org')
    w.sql("UPDATE calendar_sources SET sync_token = 'tok' WHERE account_key = %s", mine)
    done = _disconnect(w, mine_id)
    assert (done.revoked, done.n_events_deleted, done.n_matches_deleted) == (True, 0, 0)
    assert revoked == [REFRESH]
    row = w.sql(
        'SELECT status, secret_ciphertext, secret_key_id, scopes FROM calendar_accounts '
        'WHERE account_key = %s',
        mine,
    )[0]
    assert row == ('disabled', None, None, [])
    assert _held(w, mine) == (2, 6, 6)
    assert w.sql('SELECT count(*) FROM calendar_sources WHERE sync_token IS NOT NULL')[0][0] == 0


def test_a_dry_run_changes_nothing(
    w: PeopleWorld, key: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(google_api, 'revoke', lambda token: pytest.fail('a dry run calls nobody'))
    mine, mine_id = _account(w, 'anna@example.org')
    done = _disconnect(w, mine_id, purge=True, dry_run=True)
    assert (done.n_events_deleted, done.n_matches_deleted) == (6, 6)
    assert _held(w, mine) == (2, 6, 6)


class _Api:
    """The Google client of a sync: two pages of one calendar."""

    def list_events(self, calendar_id: str, *, page_token: str | None, **_: Any) -> dict[str, Any]:
        def item(name: str) -> dict[str, Any]:
            return {
                'id': name,
                'summary': name,
                'start': {'dateTime': '2026-06-13T20:00:00Z'},
                'end': {'dateTime': '2026-06-13T21:00:00Z'},
                'updated': '2026-06-01T10:00:00Z',
            }

        if page_token is None:
            return {'items': [item('page-one')], 'nextPageToken': 'two'}
        return {'items': [item('page-two')], 'nextSyncToken': 'SYNC-TOKEN'}


@pytest.mark.parametrize('purge', [False, True])
def test_a_sync_running_when_the_person_disconnects_writes_nothing_after_it(
    w: PeopleWorld, key: None, monkeypatch: pytest.MonkeyPatch, purge: bool
) -> None:
    monkeypatch.setattr(google_api, 'revoke', lambda token: True)
    mine, mine_id = _account(w, 'anna@example.org')
    w.sql('UPDATE calendar_sources SET enabled = true WHERE account_key = %s', mine)

    class Ctx:
        """The job context: the second write of the sync is preceded by the person's disconnect."""

        def __init__(self) -> None:
            self.writes = 0

        def cancelled(self) -> bool:
            return False

        @asynccontextmanager
        async def session(self) -> AsyncIterator[Any]:
            self.writes += 1
            if self.writes == 2:
                async with async_session_factory()() as other:
                    await accounts.disconnect(
                        other, w.project, str(mine_id), purge=purge, dry_run=False
                    )
            async with async_session_factory()() as session, project_tx(session, w.project):
                yield session

    async def go() -> None:
        with w.bound():
            async with async_session_factory()() as session, project_tx(session, w.project):
                (source,) = (await repo.sources_of(session, w.project, mine))[:1]
            now = dt.datetime.now(dt.UTC)
            plan = google_sync.Plan(False, now, google_sync.window_for(None, now), mine)
            with pytest.raises(google_sync.DisconnectedError):
                await google_sync._pass(Ctx(), w.project, _Api(), source, None, plan)  # type: ignore[arg-type]

    asyncio.run(go())

    def entries(name: str) -> int:
        return w.sql(
            'SELECT count(*) FROM calendar_events WHERE project_id = %s AND external_id = %s',
            w.project,
            name,
        )[0][0]

    assert entries('page-one') == (0 if purge else 1)  # written before the disconnect: a snapshot
    assert entries('page-two') == 0
    assert (
        w.sql(
            'SELECT count(*) FROM calendar_sources WHERE project_id = %s AND sync_token IS NOT NULL',
            w.project,
        )[0][0]
        == 0
    )
    status = w.sql('SELECT status FROM calendar_accounts WHERE account_key = %s', mine)
    assert status == ([] if purge else [('disabled',)])


def test_the_secret_column_holds_ciphertext_only(w: PeopleWorld, key: None) -> None:
    mine, _ = _account(w, 'anna@example.org')
    (blob,) = w.sql('SELECT secret_ciphertext FROM calendar_accounts WHERE account_key = %s', mine)[
        0
    ]
    assert REFRESH.encode() not in bytes(blob)


# --- plan ---------------------------------------------------------------------------------


def test_the_counts_of_one_account_use_the_source_index_not_a_scan_of_the_entries(
    w: PeopleWorld,
) -> None:
    w.sql(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
        "SELECT %s, 'google', 'a' || g, 'active' FROM generate_series(1, 10) g",
        w.project,
    )
    w.sql(
        'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone) '
        "SELECT %s, a.account_key, 'c' || g, 't', 'UTC' FROM calendar_accounts a, "
        'generate_series(1, 4) g WHERE a.project_id = %s',
        w.project,
        w.project,
    )
    w.sql(
        'INSERT INTO calendar_events (project_id, source_key, external_id, summary, time_zone, '
        "event_type, status, visibility, updated_at, start_at) SELECT %s, s.source_key, 'e' || g, 'x', "
        "'UTC', 'default', 'confirmed', 'default', now(), now() FROM calendar_sources s, "
        'generate_series(1, 5000) g WHERE s.project_id = %s',
        w.project,
        w.project,
    )
    w.sql('ANALYZE calendar_accounts')
    w.sql('ANALYZE calendar_sources')
    w.sql('ANALYZE calendar_events')
    account_key = w.sql(
        'SELECT min(account_key) FROM calendar_accounts WHERE project_id = %s', w.project
    )[0][0]
    compiled = repo.counts_statement(w.project, account_key).compile(dialect=postgresql.dialect())
    with psycopg.connect(w.pg.conninfo('super')) as conn:
        plan = '\n'.join(
            r[0] for r in app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params)
        )
    assert 'Seq Scan on calendar_events' not in plan, plan
    assert 'uq_calendar_events_source_external' in plan, plan
