"""A Google Calendar entry as the stored row: the kept fields, all-day and timed entries, cancelled ones."""

from __future__ import annotations

import datetime as dt
from typing import Any

from src.domain.calendar_events import Change, change_of


UTC = dt.UTC
NOW = dt.datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


def entry(**over: Any) -> dict[str, Any]:
    return {
        'id': 'abc',
        'status': 'confirmed',
        'summary': 'Dinner',
        'description': 'bring the wine',
        'location': 'Lisbon',
        'start': {'dateTime': '2026-06-13T20:00:00+01:00', 'timeZone': 'Europe/Lisbon'},
        'end': {'dateTime': '2026-06-13T22:00:00+01:00', 'timeZone': 'Europe/Lisbon'},
        'eventType': 'default',
        'visibility': 'private',
        'updated': '2026-06-01T10:00:00.000Z',
        'attendees': [{'email': 'bea@example.org'}],
        'organizer': {'email': 'anna@example.org'},
        'conferenceData': {'entryPoints': []},
        **over,
    }


def row(**over: Any) -> dict[str, Any]:
    made = change_of(entry(**over), 'UTC', keep_description=False, now=NOW)
    assert made is not None
    assert made.row is not None
    return made.row


def test_a_timed_entry_keeps_its_instants_and_its_own_zone() -> None:
    made = row()
    assert made['start_at'] == dt.datetime(2026, 6, 13, 19, 0, tzinfo=UTC)
    assert made['end_at'] == dt.datetime(2026, 6, 13, 21, 0, tzinfo=UTC)
    assert (made['start_date'], made['end_date']) == (None, None)
    assert made['time_zone'] == 'Europe/Lisbon'
    assert made['updated_at'] == dt.datetime(2026, 6, 1, 10, 0, tzinfo=UTC)


def test_an_all_day_entry_keeps_its_dates_and_the_calendars_zone() -> None:
    made = row(start={'date': '2026-06-13'}, end={'date': '2026-06-14'}, eventType='birthday')
    assert (made['start_date'], made['end_date']) == (dt.date(2026, 6, 13), dt.date(2026, 6, 14))
    assert (made['start_at'], made['end_at']) == (None, None)
    assert made['time_zone'] == 'UTC'
    assert made['event_type'] == 'birthday'


def test_only_the_kept_fields_are_stored_never_people_or_conference_data() -> None:
    made = row()
    assert set(made) == {
        'external_id',
        'recurring_event_id',
        'original_start',
        'recurrence',
        'summary',
        'description',
        'location_text',
        'start_at',
        'end_at',
        'start_date',
        'end_date',
        'time_zone',
        'event_type',
        'status',
        'visibility',
        'updated_at',
    }
    assert 'bea@example.org' not in repr(made)
    assert 'anna@example.org' not in repr(made)


def test_the_description_is_kept_only_when_the_setting_allows_it() -> None:
    off = change_of(entry(), 'UTC', keep_description=False, now=NOW)
    on = change_of(entry(), 'UTC', keep_description=True, now=NOW)
    assert off is not None
    assert on is not None
    assert off.row is not None
    assert on.row is not None
    assert off.row['description'] is None
    assert on.row['description'] == 'bring the wine'


def test_missing_words_get_the_defaults_and_a_missing_summary_is_empty() -> None:
    made = row(summary=None, visibility=None, eventType=None, status=None, updated=None)
    assert (made['summary'], made['visibility'], made['event_type'], made['status']) == (
        '',
        'default',
        'default',
        'confirmed',
    )
    assert made['updated_at'] == NOW


def test_a_cancelled_entry_is_a_delete() -> None:
    assert change_of(
        {'id': 'abc', 'status': 'cancelled'}, 'UTC', keep_description=False, now=NOW
    ) == Change('abc', None)


def test_a_cancelled_instance_of_a_recurring_entry_is_a_delete_too() -> None:
    gone = {
        'id': 'abc_20260613',
        'status': 'cancelled',
        'recurringEventId': 'abc',
        'originalStartTime': {'date': '2026-06-13'},
    }
    assert change_of(gone, 'UTC', keep_description=False, now=NOW) == Change('abc_20260613', None)


def test_an_instance_keeps_its_master_and_the_start_it_had_in_the_series() -> None:
    made = row(
        id='abc_20260613',
        recurringEventId='abc',
        originalStartTime={'date': '2026-06-13'},
    )
    assert made['recurring_event_id'] == 'abc'
    assert made['original_start'] == dt.datetime(2026, 6, 13, tzinfo=UTC)
    assert made['recurrence'] is None


def test_the_recurrence_lines_of_a_master_are_kept() -> None:
    made = row(recurrence=['RRULE:FREQ=YEARLY', 'EXDATE;VALUE=DATE:20270613'])
    assert made['recurrence'] == ['RRULE:FREQ=YEARLY', 'EXDATE;VALUE=DATE:20270613']
    assert row()['recurrence'] is None


def test_an_entry_without_an_id_is_ignored() -> None:
    assert change_of({'summary': 'x'}, 'UTC', keep_description=False, now=NOW) is None
