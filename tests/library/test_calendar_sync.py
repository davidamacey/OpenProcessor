"""The calendar sync job against a recorded fake of Google's events endpoint (no network).

Full sync, then incremental with the sync token; deleted entries; a reset when the token expires; backoff
on a rate limit; a revoked grant that stops the account and writes a feed event; the description kept only
when the setting says so. The rows are dicts (the SQL is the database tests'), the Google libraries run
for real against ``SyncWorld``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _calendar_fakes import PROJECT, REFRESH_TOKEN, FakeTx, secrets_folder
from _calendar_sync_fakes import USAGE_LIMIT, FakeCtx, SyncRepo, SyncWorld, page, timed
from cryptography.fernet import Fernet
from tenacity import wait_none

from src.services.library.calendar import google_sync, secrets as calendar_secrets, sync_common
from src.tasks.runtime.context import JobResult
from tests._fake_args import present


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

ANNA = 'anna@example.org'
FAMILY = 'family@group.calendar.google.com'


def instance(master: str, day: int) -> dict[str, Any]:
    """One occurrence of a recurring entry as ``events.instances`` lists it (id: master + original start)."""
    return timed(
        f'{master}_202606{day:02d}',
        day=day,
        recurringEventId=master,
        originalStartTime={'dateTime': f'2026-06-{day:02d}T20:00:00+01:00'},
    )


def recurring(
    external_id: str = 'r1', rule: str = 'RRULE:FREQ=WEEKLY', **over: Any
) -> dict[str, Any]:
    return timed(external_id, recurrence=[rule], **over)


class Setup:
    def __init__(self, repo: SyncRepo, world: SyncWorld, tx: FakeTx, published: list[Any]) -> None:
        self.repo, self.world, self.tx, self.published = repo, world, tx, published
        self.keep_description = False
        self.matched: list[tuple[int, list[str]]] = []
        self.account = repo.put_account(ANNA)
        sealed = calendar_secrets.seal(REFRESH_TOKEN)
        repo.secrets[self.account.account_key] = (sealed.ciphertext, sealed.key_id)
        self.anna = repo.add_source(self.account.account_key, ANNA, time_zone='Europe/Lisbon')
        self.family = repo.add_source(self.account.account_key, FAMILY, enabled=True)
        self.seen_tx: list[bool] = []
        world.on_call = lambda _call: self.seen_tx.append(tx.open)

    def run(self) -> Any:
        ctx = FakeCtx(self.account.account_id, self.tx)
        self.ctx = ctx
        return asyncio.run(google_sync.run_account_sync(ctx))

    def asked(self, calendar: str) -> list[dict[str, Any]]:
        return [c.params for c in self.world.asked.get(calendar, [])]

    def stored(self, source: Any) -> dict[str, dict[str, Any]]:
        return self.repo.stored[source.source_key]


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Setup:
    secrets_folder(tmp_path, monkeypatch)
    repo, tx, world = SyncRepo(), FakeTx(), SyncWorld().install(monkeypatch)
    published: list[Any] = []
    made = Setup(repo, world, tx, published)

    async def read_values(session: Any, project: uuid.UUID) -> Any:
        return SimpleNamespace(calendar_store_descriptions=made.keep_description)

    async def publish(
        event_type: str, payload: dict[str, Any], *, project: Any, session: Any
    ) -> None:
        published.append((event_type, payload, project, tx.open))

    @asynccontextmanager
    async def bound(ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    monkeypatch.setattr(google_sync, 'repo', repo)
    monkeypatch.setattr(sync_common, 'repo', repo)
    monkeypatch.setattr(google_sync, 'settings', SimpleNamespace(read_values=read_values))
    monkeypatch.setattr(sync_common, 'apublish', publish)
    monkeypatch.setattr(google_sync, 'bound_job_project', bound)
    monkeypatch.setattr(google_sync, 'BACKOFF', wait_none())

    async def match_changed(session: Any, project: Any, source_key: int, ids: list[str]) -> int:
        made.matched.append((source_key, ids))
        return 0

    monkeypatch.setattr(google_sync, 'matching', SimpleNamespace(match_changed=match_changed))
    return made


# --- full, then incremental ----------------------------------------------------------------------


def test_a_full_sync_pages_through_a_calendar_and_keeps_the_sync_token(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(
        ANNA,
        page([timed('a1'), timed('a2', day=14)], next_page='p2'),
        page([timed('a3', day=15)], sync='TOKEN-1'),
    )
    done = setup.run()
    assert done == {'sources': 1, 'upserted': 3, 'deleted': 0, 'resets': 0}
    assert set(setup.stored(setup.anna)) == {'a1', 'a2', 'a3'}
    assert setup.anna.sync_token == 'TOKEN-1'
    first, second = setup.asked(ANNA)
    assert 'syncToken' not in first
    assert second['pageToken'] == 'p2'
    for params in (first, second):
        assert params['singleEvents'] == 'false'
        assert params['showDeleted'] == 'true'
    assert setup.repo.rows[setup.account.account_key].last_error is None
    assert setup.repo.rows[setup.account.account_key].last_sync_at is not None


def test_the_entries_a_pass_wrote_are_matched_to_events_and_a_quiet_pass_is_not(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    setup.world.script(
        ANNA, page([timed('a1'), timed('a2', day=14)], sync='TOKEN-1'), page([], sync='TOKEN-2')
    )
    setup.run()
    setup.run()
    assert setup.matched == [(setup.anna.source_key, ['a1', 'a2'])]


def test_an_incremental_sync_sends_the_token_and_applies_changes_and_deletions(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([timed('a1'), timed('a2', day=14)], sync='TOKEN-1'))
    setup.run()
    setup.world.script(
        ANNA,
        page(
            [
                timed('a1', summary='Dinner moved'),
                {'id': 'a2', 'status': 'cancelled'},
                timed('a9', day=20),
            ],
            sync='TOKEN-2',
        ),
    )
    done = setup.run()
    assert done == {'sources': 1, 'upserted': 2, 'deleted': 1, 'resets': 0}
    assert set(setup.stored(setup.anna)) == {'a1', 'a9'}
    assert setup.stored(setup.anna)['a1']['summary'] == 'Dinner moved'
    assert setup.anna.sync_token == 'TOKEN-2'
    assert setup.asked(ANNA)[-1]['syncToken'] == 'TOKEN-1'
    assert setup.asked(ANNA)[-1]['showDeleted'] == 'true'  # the same parameters as the full pass


def test_an_expired_token_runs_a_full_sync_that_drops_only_what_google_no_longer_lists(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([timed('a1'), timed('a2', day=14)], sync='TOKEN-1'))
    setup.run()
    setup.world.script(
        ANNA,
        (410, {'error': {'code': 410}}),
        page([timed('a1'), timed('a3', day=15)], sync='TOKEN-9'),
    )
    done = setup.run()
    assert done == {'sources': 1, 'upserted': 2, 'deleted': 1, 'resets': 1}
    assert set(setup.stored(setup.anna)) == {'a1', 'a3'}
    assert setup.repo.deleted == [
        'a2'
    ]  # a1 was never deleted: its row, and what hangs on it, stays
    assert setup.anna.sync_token == 'TOKEN-9'
    assert 'syncToken' not in setup.asked(ANNA)[-1]


def test_a_full_sync_drops_the_entries_google_no_longer_lists(setup: Setup) -> None:
    setup.family.enabled = False
    setup.repo.stored[setup.anna.source_key]['old'] = {
        'external_id': 'old'
    }  # left from before a reconnect
    setup.world.script(ANNA, page([timed('a1')], sync='TOKEN-1'))
    done = setup.run()
    assert done['deleted'] == 1
    assert set(setup.stored(setup.anna)) == {'a1'}


def test_only_the_switched_on_calendars_are_asked(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([], sync='T'))
    setup.run()
    assert FAMILY not in setup.world.asked


def test_a_cancelled_occurrence_of_a_recurring_entry_is_deleted_like_any_cancelled_entry(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    master = timed('r1', recurrence=['RRULE:FREQ=YEARLY'])
    setup.world.script(ANNA, page([master], sync='T1'))
    setup.world.script_instances(ANNA, 'r1', page([instance('r1', 13), instance('r1', 20)]))
    setup.run()
    assert set(setup.stored(setup.anna)) == {'r1', 'r1_20260613', 'r1_20260620'}
    gone = {'id': 'r1_20260613', 'status': 'cancelled', 'recurringEventId': 'r1'}
    setup.world.script(ANNA, page([gone], sync='T2'))
    setup.run()
    assert set(setup.stored(setup.anna)) == {'r1', 'r1_20260620'}
    assert len(setup.world.asked_instances[(ANNA, 'r1')]) == 1  # the master did not change


def test_a_stop_asked_for_between_pages_keeps_the_pages_and_not_the_token(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([timed('a1')], next_page='p2'), page([timed('a2')], sync='T'))
    ctx = FakeCtx(setup.account.account_id, setup.tx)
    ctx.cancel_after_sessions = 2  # the read of the account, then the first page

    asyncio.run(google_sync.run_account_sync(ctx))
    assert set(setup.stored(setup.anna)) == {'a1'}
    assert setup.anna.sync_token is None
    assert len(setup.asked(ANNA)) == 1


# --- what is stored ------------------------------------------------------------------------------


def test_nothing_of_the_people_in_an_entry_is_stored(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([timed('a1', organizer={'email': 'anna@example.org'})], sync='T'))
    setup.run()
    assert 'bea@example.org' not in repr(setup.repo.stored)


@pytest.mark.parametrize('keep', [False, True])
def test_the_description_is_asked_for_and_stored_only_when_the_setting_is_on(
    setup: Setup, keep: bool
) -> None:
    setup.family.enabled = False
    setup.keep_description = keep
    setup.world.script(ANNA, page([timed('a1')], sync='T'))
    setup.run()
    stored = setup.stored(setup.anna)['a1']['description']
    fields = setup.asked(ANNA)[0]['fields']
    assert (stored, 'description' in fields) == (('private notes', True) if keep else (None, False))


# --- recurring entries: Google lists their occurrences (events.instances), nothing is expanded here ---


def _bound(params: dict[str, Any], key: str) -> dt.datetime:
    return dt.datetime.fromisoformat(params[key])


def test_a_new_recurring_entry_gets_its_occurrences_from_google_for_the_library_window(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    setup.repo.first_photo = dt.date(2024, 3, 9)
    setup.world.script(ANNA, page([recurring()], sync='T'))
    setup.world.script_instances(ANNA, 'r1', page([instance('r1', 13), instance('r1', 20)]))
    done = setup.run()
    assert done == {'sources': 1, 'upserted': 3, 'deleted': 0, 'resets': 0}
    stored = setup.stored(setup.anna)
    assert set(stored) == {'r1', 'r1_20260613', 'r1_20260620'}
    assert stored['r1_20260613']['recurring_event_id'] == 'r1'
    assert stored['r1_20260613']['recurrence'] is None
    (call,) = setup.world.asked_instances[(ANNA, 'r1')]
    assert _bound(call.params, 'timeMin') == dt.datetime(2024, 3, 9, tzinfo=dt.UTC)
    ahead = _bound(call.params, 'timeMax') - dt.datetime.now(dt.UTC)
    assert dt.timedelta(days=364) < ahead < dt.timedelta(days=366)
    assert call.params['maxResults'] == google_sync.INSTANCE_PAGE
    assert (setup.anna.instances_from, setup.anna.instances_to) == (
        dt.datetime(2024, 3, 9, tzinfo=dt.UTC),
        _bound(call.params, 'timeMax'),
    )


def test_a_library_without_photos_gets_a_year_back_and_a_year_ahead(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([recurring()], sync='T'))
    setup.world.script_instances(ANNA, 'r1', page([]))
    setup.run()
    (call,) = setup.world.asked_instances[(ANNA, 'r1')]
    behind = dt.datetime.now(dt.UTC) - _bound(call.params, 'timeMin')
    assert dt.timedelta(days=364) < behind < dt.timedelta(days=367)


def test_an_unchanged_recurring_entry_is_not_asked_again_while_the_window_holds(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([recurring()], sync='T1'), page([], sync='T2'))
    setup.world.script_instances(ANNA, 'r1', page([instance('r1', 13)]))
    setup.run()
    setup.run()
    assert len(setup.world.asked_instances[(ANNA, 'r1')]) == 1
    assert set(setup.stored(setup.anna)) == {'r1', 'r1_20260613'}


def test_a_changed_recurring_entry_replaces_its_occurrences(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([recurring()], sync='T1'))
    setup.world.script_instances(ANNA, 'r1', page([instance('r1', 13), instance('r1', 20)]))
    setup.run()
    setup.world.script(ANNA, page([recurring(summary='Changed')], sync='T2'))
    setup.world.script_instances(ANNA, 'r1', page([instance('r1', 20)]))
    done = setup.run()
    assert done == {'sources': 1, 'upserted': 2, 'deleted': 1, 'resets': 0}
    assert set(setup.stored(setup.anna)) == {'r1', 'r1_20260620'}


def test_an_older_photo_makes_every_recurring_entry_fetch_again_for_the_wider_window(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    setup.repo.first_photo = dt.date(2025, 1, 1)
    setup.world.script(ANNA, page([recurring()], sync='T1'), page([], sync='T2'))
    setup.world.script_instances(
        ANNA, 'r1', page([instance('r1', 13)]), page([instance('r1', 13), instance('r1', 20)])
    )
    setup.run()
    setup.repo.first_photo = dt.date(2020, 1, 1)
    setup.run()
    first, second = setup.world.asked_instances[(ANNA, 'r1')]
    assert _bound(first.params, 'timeMin').year == 2025
    assert _bound(second.params, 'timeMin') == dt.datetime(2020, 1, 1, tzinfo=dt.UTC)
    assert setup.anna.instances_from == dt.datetime(2020, 1, 1, tzinfo=dt.UTC)
    assert set(setup.stored(setup.anna)) == {'r1', 'r1_20260613', 'r1_20260620'}


def test_a_recurring_entry_deleted_at_google_takes_its_occurrences_with_it(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([recurring()], sync='T1'))
    setup.world.script_instances(ANNA, 'r1', page([instance('r1', 13)]))
    setup.run()
    setup.world.script(ANNA, page([{'id': 'r1', 'status': 'cancelled'}], sync='T2'))
    done = setup.run()
    assert done['deleted'] == 2
    assert setup.stored(setup.anna) == {}


def test_a_full_pass_keeps_the_occurrences_of_the_entries_google_still_lists(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([recurring()], sync='T1'))
    setup.world.script_instances(ANNA, 'r1', page([instance('r1', 13)]))
    setup.run()
    setup.anna.sync_token = None  # a reset: the next pass is a full one
    setup.anna.instances_from = None
    setup.world.script(ANNA, page([recurring()], sync='T2'))
    setup.world.script_instances(ANNA, 'r1', page([instance('r1', 13)]))
    setup.run()
    assert set(setup.stored(setup.anna)) == {'r1', 'r1_20260613'}


@pytest.mark.parametrize(
    'rule', ['RRULE:FREQ=DAILY;BYMONTH=2;BYMONTHDAY=30', 'RRULE:FREQ=MINUTELY']
)
def test_a_crafted_rule_costs_what_google_lists_and_no_more(setup: Setup, rule: str) -> None:
    setup.family.enabled = False
    setup.repo.first_photo = dt.date(2016, 1, 1)
    setup.world.script(ANNA, page([recurring(rule=rule)], sync='T'))

    def endless(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        # what Google would list for an every-minute rule: pages without end
        index = int(params.get('pageToken', '0'))
        base = dt.datetime(2016, 1, 1, tzinfo=dt.UTC) + dt.timedelta(minutes=index * 250)
        items = [
            timed(
                f'r1_{index}_{n}',
                recurringEventId='r1',
                start={'dateTime': (base + dt.timedelta(minutes=n)).isoformat()},
                end={'dateTime': (base + dt.timedelta(minutes=n + 1)).isoformat()},
            )
            for n in range(250)
        ]
        return 200, {'items': items, 'nextPageToken': str(index + 1)}

    if 'MINUTELY' in rule:
        setup.world.instances_from(ANNA, 'r1', endless)
    else:
        setup.world.script_instances(ANNA, 'r1', page([]))
    began = time.process_time()
    done = setup.run()
    assert time.process_time() - began < 5
    asked = setup.world.asked_instances[(ANNA, 'r1')]
    assert len(asked) <= google_sync.MAX_INSTANCES // google_sync.INSTANCE_PAGE + 1
    if 'MINUTELY' in rule:
        assert (
            len(setup.stored(setup.anna)) == google_sync.MAX_INSTANCES + 1
        )  # the master and the cap
        assert done['capped'] == 1
    else:
        assert set(setup.stored(setup.anna)) == {'r1'}
        assert 'capped' not in done


def test_the_occurrences_are_not_made_here() -> None:
    import importlib.util

    assert importlib.util.find_spec('src.domain.calendar_recurrence') is None


def test_a_failed_occurrence_fetch_keeps_the_token_back_so_the_change_comes_again(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([recurring()], sync='T'))
    setup.world.script_instances(ANNA, 'r1', *[(503, {})] * google_sync.TRIES)
    done = setup.run()
    assert isinstance(done, JobResult)
    assert setup.anna.sync_token is None
    assert setup.anna.instances_from is None
    assert setup.repo.account_errors[setup.account.account_key] == 'google_unavailable'


# --- Google's limits and failures -----------------------------------------------------------------


def test_a_rate_limit_is_retried_with_backoff_until_it_clears(setup: Setup) -> None:
    setup.family.enabled = False
    limited = (403, USAGE_LIMIT)
    setup.world.script(ANNA, limited, (429, {}), page([timed('a1')], sync='T'))
    done = setup.run()
    assert done['upserted'] == 1
    assert len(setup.asked(ANNA)) == 3


def test_a_calendar_that_stays_rate_limited_ends_the_pass_with_an_error_and_the_others_go_on(
    setup: Setup,
) -> None:
    setup.world.script(ANNA, *[(429, {})] * google_sync.TRIES)
    setup.world.script(FAMILY, page([timed('f1')], sync='F'))
    done = setup.run()
    assert isinstance(done, JobResult)
    assert done.with_errors is True
    assert done.result == {'sources': 1, 'upserted': 1, 'deleted': 0, 'resets': 0}
    assert setup.repo.account_errors[setup.account.account_key] == 'google_rate_limited'
    assert set(setup.stored(setup.family)) == {'f1'}
    assert setup.anna.sync_token is None
    assert setup.repo.rows[setup.account.account_key].status == 'active'


def test_a_server_error_is_retried_too(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, (503, {}), page([timed('a1')], sync='T'))
    assert setup.run()['upserted'] == 1


def test_a_calendar_google_refuses_is_reported_and_the_pass_goes_on(setup: Setup) -> None:
    setup.world.script(ANNA, (404, {'error': {'code': 404}}))
    setup.world.script(FAMILY, page([timed('f1')], sync='F'))
    done = setup.run()
    assert isinstance(done, JobResult)
    assert setup.repo.account_errors[setup.account.account_key] == 'google_refused'
    assert set(setup.stored(setup.family)) == {'f1'}


# --- a disconnect while a sync runs --------------------------------------------------------------------


def _disconnect_at_events_call(setup: Setup, number: int) -> None:
    """The person disconnects (the first step of a disconnect) while Google answers the Nth events call."""
    seen = setup.world.on_call
    events: list[Any] = []

    def hook(call: Any) -> None:
        assert seen is not None
        seen(call)
        if '/events' in call.url:
            events.append(call)
            if len(events) == number:
                asyncio.run(setup.repo.claim_disconnect(None, PROJECT, setup.account.account_key))

    setup.world.on_call = hook


def test_a_sync_running_when_the_person_disconnects_writes_nothing_more(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([timed('a1')], next_page='p2'), page([timed('a2')], sync='T'))
    _disconnect_at_events_call(setup, 2)
    done = setup.run()
    assert done == {'status': 'disconnected'}
    assert set(setup.stored(setup.anna)) == {'a1'}  # the page written before the disconnect
    assert setup.anna.sync_token is None
    assert setup.repo.rows[setup.account.account_key].status == 'disabled'
    assert setup.repo.account_errors == {}  # no finish_account either


def test_a_grant_revoked_after_the_disconnect_does_not_ask_the_person_to_reconnect(
    setup: Setup,
) -> None:
    setup.family.enabled = False
    # Google answers the revoked token 401, and google-auth refreshes and asks again (twice)
    setup.world.script(ANNA, page([timed('a1')], next_page='p2'), *[(401, {})] * 3)
    _disconnect_at_events_call(setup, 2)
    done = setup.run()
    assert done == {'status': 'disconnected'}
    row = setup.repo.rows[setup.account.account_key]
    assert (row.status, row.last_error) == ('disabled', None)
    assert setup.published == []  # no calendar.needs_reauth event


# --- a revoked grant -----------------------------------------------------------------------------


def test_a_revoked_grant_sets_needs_reauth_writes_a_feed_event_and_stops(setup: Setup) -> None:
    setup.world.refresh_error = 'invalid_grant'
    done = setup.run()
    assert isinstance(done, JobResult)
    assert done.result == {'status': 'needs_reauth', 'reason': 'grant_revoked'}
    row = setup.repo.rows[setup.account.account_key]
    assert (row.status, row.last_error) == ('needs_reauth', 'grant_revoked')
    ((event, payload, project, in_tx),) = setup.published
    assert event == 'calendar.needs_reauth'
    assert payload == {'topic': 'calendar', 'account_id': str(setup.account.account_id)}
    assert project == PROJECT
    assert in_tx is True  # written with the status, in one transaction
    assert setup.world.asked == {}  # no calendar was asked after the refusal


def test_a_secret_no_key_opens_sets_needs_reauth_without_calling_google(
    tmp_path: Path, setup: Setup
) -> None:
    (tmp_path / 'token_key').write_bytes(
        Fernet.generate_key() + b'\n'
    )  # a restore with another key file
    done = setup.run()
    assert isinstance(done, JobResult)
    assert done.result == {'status': 'needs_reauth', 'reason': 'secret_unreadable'}
    assert setup.world.calls == []
    assert setup.repo.rows[setup.account.account_key].status == 'needs_reauth'
    assert len(setup.published) == 1


def test_a_missing_key_file_is_the_same(tmp_path: Path, setup: Setup) -> None:
    (tmp_path / 'token_key').unlink()
    done = setup.run()
    assert isinstance(done, JobResult)
    assert present(done.result)['reason'] == 'secret_unreadable'
    assert setup.repo.rows[setup.account.account_key].status == 'needs_reauth'


def test_an_account_that_needs_reauth_is_not_synced(setup: Setup) -> None:
    asyncio.run(
        setup.repo.mark_needs_reauth(None, PROJECT, setup.account.account_key, 'grant_revoked')
    )
    assert setup.run() == {'status': 'needs_reauth'}
    assert setup.world.calls == []


def test_an_account_that_is_gone_ends_the_job_quietly(setup: Setup) -> None:
    ctx = FakeCtx(uuid.uuid4(), setup.tx)
    assert asyncio.run(google_sync.run_account_sync(ctx)) == {'status': 'gone'}


def test_a_missing_google_client_is_reported_not_treated_as_a_revoked_grant(
    tmp_path: Path, setup: Setup
) -> None:
    (tmp_path / 'google_oauth_client.json').unlink()
    done = setup.run()
    assert isinstance(done, JobResult)
    assert done.result == {'status': 'failed', 'reason': 'google_client_missing'}
    assert setup.repo.rows[setup.account.account_key].status == 'active'
    assert setup.published == []


# --- process -------------------------------------------------------------------------------------


def test_every_call_to_google_is_bounded_and_no_transaction_is_open_during_one(
    setup: Setup,
) -> None:
    setup.world.script(ANNA, page([timed('a1')], sync='A'))
    setup.world.script(FAMILY, page([timed('f1')], sync='F'))
    setup.run()
    events = [c for c in setup.world.calls if '/events' in c.url]
    assert len(events) == 2
    assert all(c.timeout is not None for c in setup.world.calls)
    assert setup.seen_tx == [False] * len(setup.world.calls)
    assert setup.tx.opened >= 4


def test_the_job_reports_progress_per_calendar(setup: Setup) -> None:
    setup.world.script(ANNA, page([], sync='A'))
    setup.world.script(FAMILY, page([], sync='F'))
    setup.run()
    assert [c[:3] for c in setup.ctx.progress_calls] == [(1, 2, 'calendars'), (2, 2, 'calendars')]


def test_an_entry_without_an_update_time_gets_the_time_of_the_pass(setup: Setup) -> None:
    setup.family.enabled = False
    setup.world.script(ANNA, page([timed('a1', updated=None)], sync='T'))
    setup.run()
    stored = setup.stored(setup.anna)['a1']['updated_at']
    assert abs(dt.datetime.now(dt.UTC) - stored) < dt.timedelta(minutes=5)
