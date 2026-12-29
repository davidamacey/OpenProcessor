"""The calendar's stored entries against a real PostgreSQL (pending the wave run: needs the test database).

The window read of ``GET {L}/calendar/events`` (stored entries, a recurring entry's occurrences as the rows Google
listed, only the calendars switched on, a private title masked, paged by cursor), and the statements of the
sync: upserts that write only what changed, deletes (a recurring entry takes its occurrences with it), the full
pass after a 410 that keeps the matches of what Google still lists, the sync token and the occurrence window, the
switches and the tick's list.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
from typing import TYPE_CHECKING, Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.db.repos import library_calendar as repo
from src.db.session import async_session_factory
from src.domain.calendar_events import change_of
from src.domain.calendar_remote import RemoteCalendar
from src.domain.calendar_words import PRIVATE_SUMMARY
from src.schemas.curation.library_calendar import CalendarEvents, CalendarEventsQuery
from src.schemas.curation.library_create import LibrarySettingsPatch
from src.services.library import settings
from src.services.library.calendar import events


if TYPE_CHECKING:
    import uuid

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

NOW = dt.datetime(2026, 11, 24, 12, 0, tzinfo=dt.UTC)


@pytest.fixture
def w(pg) -> PeopleWorld:
    return new_people_world(pg)


class Calendar:
    """An account with two calendars: Family (switched on, Lisbon) and Work (off)."""

    def __init__(self, w: PeopleWorld) -> None:
        self.w = w
        sealed = b'sealed'
        self.account = w.run(
            lambda s: repo.upsert_google_account(
                s,
                w.project,
                subject='sub-anna',
                display_name='anna@example.org',
                ciphertext=sealed,
                key_id='k',
                scopes=['s'],
            )
        )
        w.run(
            lambda s: repo.upsert_sources(
                s,
                w.project,
                self.account.account_key,
                [
                    RemoteCalendar('family', 'Family', 'Europe/Lisbon', True),
                    RemoteCalendar('work', 'Work', 'UTC', False),
                ],
            )
        )
        found = {r.external_id: r for r in self.sources()}
        self.family, self.work = found['family'], found['work']
        self.switch(self.family, True)

    def sources(self) -> list[repo.SourceRow]:
        return self.w.run(lambda s: repo.sources_of(s, self.w.project, self.account.account_key))

    def switch(self, source: repo.SourceRow, on: bool) -> None:
        self.w.run(
            lambda s: repo.set_enabled(
                s, self.w.project, self.account.account_key, [source.source_id], on
            )
        )

    def put(self, source: repo.SourceRow, *items: dict[str, Any]) -> int:
        rows = []
        for item in items:
            made = change_of(item, source.time_zone, keep_description=True, now=NOW)
            assert made is not None
            assert made.row is not None
            rows.append(made.row)
        return self.w.run(lambda s: repo.upsert_events(s, self.w.project, source.source_key, rows))

    def stored(self, source: repo.SourceRow) -> set[str]:
        got = self.w.sql(
            'SELECT external_id FROM calendar_events WHERE source_key = %s', source.source_key
        )
        return {r[0] for r in got}


def timed(external_id: str, day: int, hour: int = 20, **over: Any) -> dict[str, Any]:
    return {
        'id': external_id,
        'summary': f'Entry {external_id}',
        'start': {
            'dateTime': f'2026-06-{day:02d}T{hour:02d}:00:00+01:00',
            'timeZone': 'Europe/Lisbon',
        },
        'end': {
            'dateTime': f'2026-06-{day:02d}T{hour + 1:02d}:00:00+01:00',
            'timeZone': 'Europe/Lisbon',
        },
        'updated': '2026-06-01T10:00:00Z',
        **over,
    }


def all_day(external_id: str, start: str, end: str, **over: Any) -> dict[str, Any]:
    return {
        'id': external_id,
        'summary': f'Day {external_id}',
        'start': {'date': start},
        'end': {'date': end},
        'updated': '2026-06-01T10:00:00Z',
        **over,
    }


def listed(w: PeopleWorld, **query: Any) -> CalendarEvents:
    q = CalendarEventsQuery.model_validate({'from': '2026-06-01', 'to': '2026-06-30', **query})

    async def go() -> CalendarEvents:
        with w.bound():
            async with async_session_factory()() as session:
                return await events.list_events(session, w.project, q)

    return asyncio.run(go())


def titles(page: CalendarEvents) -> list[str]:
    return [e.summary for e in page.events]


def test_the_window_lists_timed_and_all_day_entries_in_start_order_at_their_own_time(
    w: PeopleWorld,
) -> None:
    c = Calendar(w)
    outside = timed('outside', 3)
    outside['start'] = {'dateTime': '2026-07-03T09:00:00+01:00'}
    c.put(
        c.family,
        timed('late', 20),
        timed('early', 3, hour=9),
        all_day('trip', '2026-06-10', '2026-06-12'),
        outside,
    )
    page = listed(w)
    assert titles(page) == ['Entry early', 'Day trip', 'Entry late']
    early, trip, _ = page.events
    assert (early.start, early.end, early.all_day) == (
        '2026-06-03T09:00:00',
        '2026-06-03T10:00:00',
        False,
    )
    assert (trip.start, trip.end, trip.all_day) == ('2026-06-10', '2026-06-12', True)
    assert (page.total, page.total_capped, page.next_cursor) == (3, False, None)
    assert early.source_title == 'Family'


def test_a_calendar_that_is_off_is_left_out_until_it_is_switched_on(w: PeopleWorld) -> None:
    c = Calendar(w)
    c.put(c.family, timed('f', 5))
    c.put(c.work, timed('k', 6))
    assert titles(listed(w)) == ['Entry f']
    c.switch(c.work, True)
    assert titles(listed(w)) == ['Entry f', 'Entry k']


def test_a_private_title_is_masked_and_its_place_is_never_served(w: PeopleWorld) -> None:
    c = Calendar(w)
    c.put(
        c.family,
        timed('p', 5, visibility='private', location='a secret place'),
        timed('c', 6, visibility='confidential'),
        timed('x', 7, status='confirmed'),
    )
    page = listed(w)
    assert titles(page) == [PRIVATE_SUMMARY, PRIVATE_SUMMARY, 'Entry x']
    assert 'secret place' not in page.model_dump_json()


def occurrence(master: str, day: int, hour: int = 9, **over: Any) -> dict[str, Any]:
    """An occurrence as ``events.instances`` lists it: an entry of its own that names its master."""
    return timed(
        f'{master}_202606{day:02d}', day, hour=hour, recurringEventId=master,
        originalStartTime={'dateTime': f'2026-06-{day:02d}T{hour:02d}:00:00+01:00'}, **over,
    )  # fmt: skip


def test_a_recurring_entry_is_listed_by_its_occurrences_and_not_by_itself(w: PeopleWorld) -> None:
    c = Calendar(w)
    weekly = timed('w', 3, hour=9, recurrence=['RRULE:FREQ=WEEKLY'])
    c.put(
        c.family,
        weekly,
        occurrence('w', 3),
        occurrence('w', 10),
        occurrence('w', 17, hour=15, summary='Moved'),
    )
    page = listed(w)
    assert [(e.summary, e.start) for e in page.events] == [
        ('Entry w_20260603', '2026-06-03T09:00:00'),
        ('Entry w_20260610', '2026-06-10T09:00:00'),
        ('Moved', '2026-06-17T15:00:00'),
    ]
    assert page.total == 3


def test_a_birthday_from_years_ago_shows_in_its_month_through_the_row_google_listed(
    w: PeopleWorld,
) -> None:
    c = Calendar(w)
    c.put(
        c.family,
        all_day(
            'birthday', '2018-06-13', '2018-06-14', recurrence=['RRULE:FREQ=YEARLY'],
            eventType='birthday',
        ),
        all_day(
            'birthday_20260613', '2026-06-13', '2026-06-14', recurringEventId='birthday',
            originalStartTime={'date': '2026-06-13'}, eventType='birthday',
        ),
    )  # fmt: skip
    page = listed(w)
    assert [(e.start, e.end, e.event_type) for e in page.events] == [
        ('2026-06-13', '2026-06-14', 'birthday')
    ]
    assert listed(w, **{'from': '2026-07-01', 'to': '2026-07-31'}).events == []


def test_a_rule_that_never_fires_or_fires_every_minute_costs_the_read_nothing(
    w: PeopleWorld,
) -> None:
    c = Calendar(w)
    start = dt.datetime(2016, 1, 5, 9, tzinfo=dt.UTC)
    for key, rule in (
        ('never', 'RRULE:FREQ=DAILY;BYMONTH=2;BYMONTHDAY=30'),
        ('minutely', 'RRULE:FREQ=MINUTELY'),
    ):
        item = timed(key, 3, recurrence=[rule])
        item['start'] = {'dateTime': start.isoformat()}
        item['end'] = {'dateTime': (start + dt.timedelta(hours=1)).isoformat()}
        c.put(c.family, item)
    c.put(c.family, timed('plain', 5))
    began = time.perf_counter()
    page = listed(w)
    # expanding either rule takes far longer (millions of occurrences); a loaded host's one read does not
    assert time.perf_counter() - began < 2
    assert titles(page) == ['Entry plain']


def test_the_pages_walk_the_stored_rows_in_start_order_without_a_repeat(w: PeopleWorld) -> None:
    c = Calendar(w)
    c.put(
        c.family,
        timed('a', 2),
        timed('b', 9),
        timed('d', 23),
        timed('rw', 1, hour=7, recurrence=['RRULE:FREQ=WEEKLY']),
        *[occurrence('rw', day, hour=7) for day in (1, 8, 15, 22, 29)],
    )
    seen: list[tuple[str, str]] = []
    cursor = None
    for _ in range(10):
        page = listed(w, limit=2, **({'cursor': cursor} if cursor else {}))
        seen += [(e.summary, e.start) for e in page.events]
        cursor = page.next_cursor
        if cursor is None:
            break
    assert len(seen) == len(set(seen)) == 3 + 5  # three single entries, five weekly occurrences
    assert seen == sorted(seen, key=lambda s: s[1])


def test_a_window_that_is_not_dates_or_is_too_wide_is_a_400(w: PeopleWorld) -> None:
    from src.core.exceptions import RequestRejectedError

    for bad in (
        {'from': 'June', 'to': '2026-06-30'},
        {'from': '2026-06-30', 'to': '2026-06-01'},
        {'from': '2020-01-01', 'to': '2026-06-30'},
    ):
        with pytest.raises(RequestRejectedError) as caught:
            listed(w, **bad)
        assert caught.value.status_code == 400


# --- the statements of the sync -------------------------------------------------------------------


def test_an_upsert_writes_only_what_changed(w: PeopleWorld) -> None:
    c = Calendar(w)
    assert c.put(c.family, timed('a', 2), timed('b', 3)) == 2
    assert c.put(c.family, timed('a', 2), timed('b', 3)) == 0  # nothing differs
    assert c.put(c.family, timed('a', 2, summary='Renamed')) == 1
    got = w.sql(
        'SELECT summary FROM calendar_events WHERE source_key = %s AND external_id = %s',
        c.family.source_key,
        'a',
    )
    assert got[0][0] == 'Renamed'


def test_deletes_and_the_sync_token(w: PeopleWorld) -> None:
    c = Calendar(w)
    c.put(c.family, timed('a', 2), timed('b', 3), timed('d', 4))
    key = c.family.source_key
    assert w.run(lambda s: repo.delete_events(s, w.project, key, ['a', 'nope'])) == 1
    assert w.run(lambda s: repo.delete_events(s, w.project, key, [])) == 0
    assert w.run(lambda s: repo.delete_events_not_in(s, w.project, key, ['b'])) == 1  # 'd' goes
    assert c.stored(c.family) == {'b'}
    w.run(lambda s: repo.finish_source(s, w.project, key, 'TOKEN'))
    again = {r.external_id: r for r in c.sources()}['family']
    assert again.sync_token == 'TOKEN'
    assert again.full_synced_at is not None


def _match_entry(w: PeopleWorld, c: Calendar, *external_ids: str) -> dict[str, int]:
    """A confirmed match on each of these entries of the Family calendar: ``{external_id: match_key}``."""
    event = w.sql(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'event') RETURNING entity_key",
        w.project,
    )[0][0]
    made = {}
    for external_id in external_ids:
        made[external_id] = w.sql(
            'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
            "reasons, state) SELECT %s, calendar_event_key, %s, 1, '{}'::jsonb, 'accepted' "
            'FROM calendar_events WHERE source_key = %s AND external_id = %s RETURNING match_key',
            w.project,
            event,
            c.family.source_key,
            external_id,
        )[0][0]
    return made


def test_a_full_pass_after_a_410_keeps_the_confirmed_matches_of_the_entries_google_still_lists(
    w: PeopleWorld,
) -> None:
    c = Calendar(w)
    c.put(c.family, timed('kept', 2), timed('gone', 3))
    matches = _match_entry(w, c, 'kept', 'gone')
    key = c.family.source_key
    # the full pass: upsert what Google lists (unchanged and changed), then drop what it did not list
    c.put(c.family, timed('kept', 2, summary='Renamed'))
    assert w.run(lambda s: repo.delete_events_not_in(s, w.project, key, ['kept'])) == 1
    left = {
        r[0]
        for r in w.sql('SELECT match_key FROM calendar_matches WHERE project_id = %s', w.project)
    }
    assert left == {matches['kept']}


def test_a_recurring_entry_takes_its_occurrences_with_it_and_a_full_pass_keeps_them(
    w: PeopleWorld,
) -> None:
    c = Calendar(w)
    key = c.family.source_key
    c.put(
        c.family,
        timed('r', 3, recurrence=['RRULE:FREQ=WEEKLY']),
        occurrence('r', 3),
        occurrence('r', 10),
        timed('s', 4, recurrence=['RRULE:FREQ=WEEKLY']),
        occurrence('s', 4),
        timed('lone', 5),
    )
    assert w.run(lambda s: repo.master_ids(s, w.project, key)) == ['r', 's']
    # a full pass lists the masters r and lone: the occurrences of r stay, those of s and s itself go
    assert w.run(lambda s: repo.delete_events_not_in(s, w.project, key, ['r', 'lone'])) == 2
    assert c.stored(c.family) == {'r', 'r_20260603', 'r_20260610', 'lone'}
    # the occurrences Google no longer lists for r go; the others stay
    assert (
        w.run(lambda s: repo.delete_instances_not_in(s, w.project, key, 'r', ['r_20260610'])) == 1
    )
    assert c.stored(c.family) == {'r', 'r_20260610', 'lone'}
    assert w.run(lambda s: repo.delete_events(s, w.project, key, ['r'])) == 2
    assert c.stored(c.family) == {'lone'}


def test_the_window_of_the_occurrences_is_kept_with_the_sync_token(w: PeopleWorld) -> None:
    c = Calendar(w)
    key = c.family.source_key
    first, last = dt.datetime(2024, 3, 9, tzinfo=dt.UTC), dt.datetime(2027, 11, 24, tzinfo=dt.UTC)
    assert (c.family.instances_from, c.family.instances_to) == (None, None)
    w.run(lambda s: repo.finish_source(s, w.project, key, 'T1', (first, last)))
    got = {r.external_id: r for r in c.sources()}['family']
    assert (got.sync_token, got.instances_from, got.instances_to) == ('T1', first, last)
    w.run(lambda s: repo.finish_source(s, w.project, key, 'T2'))  # a pass that listed nothing again
    got = {r.external_id: r for r in c.sources()}['family']
    assert (got.sync_token, got.instances_from, got.instances_to) == ('T2', first, last)


def test_the_oldest_photo_of_the_library_is_its_earliest_capture_date(w: PeopleWorld) -> None:
    assert w.run(lambda s: repo.earliest_capture(s, w.project)) is None
    w.sql(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES '
        "('capture_parser', 'calendar-test', '1', %s) ON CONFLICT DO NOTHING",
        'd' * 64,
    )
    analyser = w.sql("SELECT analyser_id FROM analysers WHERE name = 'calendar-test'")[0][0]
    for n, taken in ((1, '2019-08-30 14:00:00'), (2, '2012-02-29 09:30:00'), (3, None)):
        w.sql(
            'INSERT INTO photo_capture (photo_key, project_id, analyser_id, taken_local, exif_status) '
            "VALUES (%s, %s, %s, %s, 'ok')",
            w.photo(n),
            w.project,
            analyser,
            taken,
        )
    assert w.run(lambda s: repo.earliest_capture(s, w.project)) == dt.date(2012, 2, 29)


def test_an_entry_of_one_calendar_is_not_touched_by_another_calendars_pass(w: PeopleWorld) -> None:
    c = Calendar(w)
    c.put(c.family, timed('same', 2))
    c.put(c.work, timed('same', 3))
    w.run(lambda s: repo.delete_events_not_in(s, w.project, c.work.source_key, []))
    assert c.stored(c.family) == {'same'}
    assert c.stored(c.work) == set()


def test_the_tick_lists_active_google_accounts_with_a_secret_and_a_calendar_on(
    w: PeopleWorld,
) -> None:
    c = Calendar(w)

    def due() -> list[uuid.UUID]:
        return w.run(lambda s: repo.syncable_account_ids(s, w.project))

    assert due() == [c.account.account_id]
    c.switch(c.family, False)
    assert due() == []
    c.switch(c.family, True)
    w.run(lambda s: repo.mark_needs_reauth(s, w.project, c.account.account_key, 'grant_revoked'))
    assert due() == []
    w.sql(
        "UPDATE calendar_accounts SET status = 'active' WHERE account_key = %s",
        c.account.account_key,
    )
    assert due() == [c.account.account_id]
    w.run(lambda s: repo.drop_secret(s, w.project, c.account.account_key))
    assert due() == []


def test_the_sync_reads_one_account_and_its_calendars(w: PeopleWorld) -> None:
    c = Calendar(w)
    target = w.run(lambda s: repo.sync_target(s, w.project, c.account.account_id))
    assert target is not None
    assert (target.provider, target.status, target.ciphertext) == ('google', 'active', b'sealed')
    on = w.run(lambda s: repo.sources_of(s, w.project, c.account.account_key, enabled_only=True))
    assert [s.external_id for s in on] == ['family']
    w.run(lambda s: repo.finish_account(s, w.project, c.account.account_key, 'google_unavailable'))
    row = w.run(lambda s: repo.get_account(s, w.project, c.account.account_id))
    assert row is not None
    assert (row.last_error, row.last_sync_at is not None) == ('google_unavailable', True)


def test_turning_store_descriptions_off_clears_the_stored_descriptions_and_nothing_else(
    w: PeopleWorld,
) -> None:
    c = Calendar(w)
    c.put(c.family, timed('d-1', 13, description='Bring the cake'))

    def with_description() -> int:
        found = w.sql(
            'SELECT count(*) FROM calendar_events WHERE project_id = %s AND description IS NOT NULL',
            w.project,
        )
        return int(found[0][0])

    assert with_description() == 1
    with w.bound():
        start = w.run(lambda s: settings.get_settings_wire(s, w.project))
        patch_on = LibrarySettingsPatch(
            calendar_store_descriptions=True, expected_revision=start.revision
        )
        on = w.run(lambda s: settings.patch_settings(s, w.project, patch_on))
        assert with_description() == 1  # turning it on removes nothing
        patch_off = LibrarySettingsPatch(
            calendar_store_descriptions=False, expected_revision=on.revision
        )
        w.run(lambda s: settings.patch_settings(s, w.project, patch_off))
    assert with_description() == 0
    assert c.stored(c.family) == {'d-1'}
