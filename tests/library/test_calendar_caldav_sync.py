"""The sync of a CalDAV account: what changed is found by the sync token, a change reads the calendar and one
guarded write stores it, a server with no incremental report is read at most hourly, a refused password stops the
account and every other failure is a word. The server is the recorded one of ``_caldav_fakes``; the database is
replaced by ``SyncRepo``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _caldav_fakes import FAMILY, PASSWORD, SERVER, USER, DavWorld, ics
from _calendar_fakes import PROJECT, FakeTx, secrets_folder
from _calendar_sync_fakes import FakeCtx, SyncRepo

from src.services.library.calendar import (
    caldav as dav,
    caldav_sync,
    google_sync,
    secrets as calendar_secrets,
    sync_common,
)
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


class World:
    def __init__(self, repo: SyncRepo, tx: FakeTx, server: DavWorld) -> None:
        self.repo, self.tx, self.server = repo, tx, server
        self.keep_description = False
        self.account = repo.put_account('anna @ dav.example.org', provider='caldav')
        sealed = calendar_secrets.seal(dav.Credentials(SERVER, USER, PASSWORD).to_secret())
        repo.secrets[self.account.account_key] = (sealed.ciphertext, sealed.key_id)
        self.source = repo.add_source(self.account.account_key, FAMILY, title='Family')
        self.matched: list[tuple[int, list[str]]] = []
        self.published: list[tuple[str, dict[str, Any]]] = []
        self.tx_open_at_server: list[bool] = []

    def run(self) -> Any:
        ctx = FakeCtx(self.account.account_id, self.tx)
        return asyncio.run(google_sync.run_account_sync(ctx))

    def stored(self) -> dict[str, dict[str, Any]]:
        return self.repo.stored[self.source.source_key]

    def reports(self, kind: str) -> int:
        return sum(1 for c in self.server.calls if c.method == 'REPORT' and kind in c.body)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    secrets_folder(tmp_path, monkeypatch)
    repo, tx = SyncRepo(), FakeTx()
    repo.first_photo = dt.date(2020, 1, 1)
    server = DavWorld().install(monkeypatch)
    server.family.put('a.ics', ics('uid-a', 'Dinner', DESCRIPTION='words'))
    server.family.put('b.ics', ics('uid-b', 'Hike', '20260614T090000Z'))
    made = World(repo, tx, server)

    async def read_values(session: Any, project: uuid.UUID) -> Any:
        return SimpleNamespace(calendar_store_descriptions=made.keep_description)

    async def publish(
        event_type: str, payload: dict[str, Any], *, project: Any, session: Any
    ) -> None:
        made.published.append((event_type, payload))

    async def match_changed(session: Any, project: Any, source_key: int, ids: list[str]) -> int:
        made.matched.append((source_key, ids))
        return 0

    @asynccontextmanager
    async def bound(ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    original = server.handle

    def handle(request: Any) -> Any:
        made.tx_open_at_server.append(tx.open)
        return original(request)

    monkeypatch.setattr(server, 'handle', handle)
    for module in (google_sync, sync_common, caldav_sync):
        monkeypatch.setattr(module, 'repo', repo)
    monkeypatch.setattr(google_sync, 'settings', SimpleNamespace(read_values=read_values))
    monkeypatch.setattr(google_sync, 'bound_job_project', bound)
    monkeypatch.setattr(sync_common, 'apublish', publish)
    monkeypatch.setattr(caldav_sync, 'matching', SimpleNamespace(match_changed=match_changed))
    return made


# -- the first pass and the passes after it ----------------------------------------------------


def test_the_first_sync_stores_the_entries_the_token_and_the_window(world: World) -> None:
    assert world.run() == {'sources': 1, 'upserted': 2, 'deleted': 0}
    assert sorted(world.stored()) == ['uid-a', 'uid-b']
    assert world.source.sync_token
    assert world.source.sync_token.startswith('tok:')
    assert world.source.instances_to is not None
    assert world.repo.account_errors[world.account.account_key] is None
    assert world.stored()['uid-a']['summary'] == 'Dinner'


def test_the_entries_of_a_pass_are_matched_and_a_pass_with_nothing_new_is_not(
    world: World,
) -> None:
    world.run()
    assert world.matched == [(world.source.source_key, ['uid-a', 'uid-b'])]
    again = world.run()
    assert again == {'sources': 1, 'upserted': 0, 'deleted': 0}
    assert len(world.matched) == 1


def test_a_pass_with_nothing_new_asks_for_no_entry(world: World) -> None:
    world.run()
    queries = world.reports('calendar-query')
    world.run()
    assert world.reports('calendar-query') == queries
    assert world.reports('sync-collection') == 2


def test_a_changed_entry_is_updated_and_a_deleted_one_goes(world: World) -> None:
    world.run()
    world.server.family.put('a.ics', ics('uid-a', 'Dinner at Anna'))
    world.server.family.delete('b.ics')
    result = world.run()
    assert result == {'sources': 1, 'upserted': 1, 'deleted': 1}
    assert {k: v['summary'] for k, v in world.stored().items()} == {'uid-a': 'Dinner at Anna'}


def test_an_entry_added_on_the_server_is_stored(world: World) -> None:
    world.run()
    world.server.family.put('c.ics', ics('uid-c', 'Picnic', '20260620T100000Z'))
    world.run()
    assert sorted(world.stored()) == ['uid-a', 'uid-b', 'uid-c']
    assert world.matched[-1] == (world.source.source_key, ['uid-a', 'uid-b', 'uid-c'])


def test_a_calendar_emptied_on_the_server_is_emptied_here(world: World) -> None:
    world.run()
    world.server.family.delete('a.ics')
    world.server.family.delete('b.ics')
    assert world.run()['deleted'] == 2
    assert world.stored() == {}


def test_the_description_is_stored_only_when_the_setting_says_so(world: World) -> None:
    world.run()
    assert world.stored()['uid-a']['description'] is None
    world.keep_description = True
    world.server.family.put('a.ics', ics('uid-a', 'Dinner', DESCRIPTION='words'))
    world.run()
    assert world.stored()['uid-a']['description'] == 'words'


def test_a_repeating_entry_is_stored_as_its_occurrences_in_the_window(world: World) -> None:
    world.server.family.put(
        'w.ics', ics('uid-w', 'Choir', '20260106T180000Z', RRULE='FREQ=WEEKLY;COUNT=4')
    )
    world.run()
    stored = {k: v for k, v in world.stored().items() if v['recurring_event_id'] == 'uid-w'}
    assert len(stored) == 4
    assert {v['summary'] for v in stored.values()} == {'Choir'}


def test_a_window_that_moved_reads_the_calendar_again_though_the_token_says_unchanged(
    world: World,
) -> None:
    world.run()
    queries = world.reports('calendar-query')
    world.source.instances_to = dt.datetime.now(dt.UTC) + dt.timedelta(days=10)
    world.run()
    assert world.reports('calendar-query') == queries + 1
    assert world.source.instances_to > dt.datetime.now(dt.UTC) + dt.timedelta(days=300)


# -- a server with no incremental report --------------------------------------------------------


def test_a_server_with_no_sync_report_keeps_no_token_and_is_read_at_most_hourly(
    world: World,
) -> None:
    world.server.sync_collection = False
    world.run()
    assert world.source.sync_token is None
    assert world.reports('calendar-query') == 1
    assert world.run() == {'sources': 0, 'upserted': 0, 'deleted': 0}
    assert world.reports('calendar-query') == 1
    world.source.full_synced_at = dt.datetime.now(dt.UTC) - dt.timedelta(hours=2)
    world.server.family.put('c.ics', ics('uid-c', 'Picnic'))
    assert world.run()['upserted'] == 3
    assert world.reports('calendar-query') == 2


# -- failures ---------------------------------------------------------------------------------


def test_a_refused_password_sets_needs_reauth_writes_a_feed_event_and_keeps_the_entries(
    world: World,
) -> None:
    world.run()
    world.server.password = 'changed-at-the-server'
    done = world.run()
    assert isinstance(done, JobResult)
    assert done.result == {'status': 'needs_reauth', 'reason': 'caldav_auth_failed'}
    row = world.repo.rows[world.account.account_key]
    assert (row.status, row.last_error) == ('needs_reauth', 'caldav_auth_failed')
    assert world.published == [
        (
            'calendar.needs_reauth',
            {'topic': 'calendar', 'account_id': str(world.account.account_id)},
        )
    ]
    assert sorted(world.stored()) == ['uid-a', 'uid-b']
    assert world.run() == {'status': 'needs_reauth'}


def test_a_secret_no_key_opens_sets_needs_reauth_without_calling_the_server(
    world: World, tmp_path: Path
) -> None:
    world.repo.secrets[world.account.account_key] = (b'not-a-fernet-token', 'x')
    done = world.run()
    assert isinstance(done, JobResult)
    assert done.result == {'status': 'needs_reauth', 'reason': 'secret_unreadable'}
    assert world.server.calls == []


def test_a_server_that_does_not_answer_is_a_word_on_the_account_and_the_entries_stay(
    world: World,
) -> None:
    world.run()
    world.server.unreachable = True
    done = world.run()
    assert isinstance(done, JobResult)
    assert done.result == {'sources': 0, 'upserted': 0, 'deleted': 0}
    assert world.repo.account_errors[world.account.account_key] == 'caldav_unreachable'
    assert sorted(world.stored()) == ['uid-a', 'uid-b']
    assert world.repo.rows[world.account.account_key].status == 'active'


def test_an_object_that_is_not_a_calendar_is_left_out_and_the_rest_is_stored(world: World) -> None:
    """``caldav`` drops an object it cannot parse before this module sees it; ``merge`` counts any that
    reaches it (``test_calendar_caldav``)."""
    world.server.family.put('x.ics', 'this is not a calendar')
    assert world.run() == {'sources': 1, 'upserted': 2, 'deleted': 0}
    assert sorted(world.stored()) == ['uid-a', 'uid-b']


def test_no_transaction_is_open_while_the_server_is_called(world: World) -> None:
    world.run()
    world.server.family.put('c.ics', ics('uid-c', 'Picnic'))
    world.run()
    assert world.tx_open_at_server
    assert not any(world.tx_open_at_server)


def test_a_disconnected_account_gets_no_write(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = dav.pull

    def disconnect_then_answer(*args: Any, **kwargs: Any) -> Any:
        got = real(*args, **kwargs)
        world.repo.secrets[world.account.account_key] = (None, None)
        return got

    monkeypatch.setattr(caldav_sync.dav, 'pull', disconnect_then_answer)
    assert world.run() == {'status': 'disconnected'}
    assert world.stored() == {}


def test_an_account_that_is_not_active_is_not_synced(world: World) -> None:
    asyncio.run(world.repo.mark_needs_reauth(None, PROJECT, world.account.account_key, 'x'))
    assert world.run() == {'status': 'needs_reauth'}
    assert world.server.calls == []


def test_the_password_is_in_no_job_result_and_no_error_word(world: World) -> None:
    world.server.password = 'changed'
    done = world.run()
    assert PASSWORD not in repr(done)
    assert PASSWORD not in repr(world.repo.rows)
    assert PASSWORD not in repr(world.published)
