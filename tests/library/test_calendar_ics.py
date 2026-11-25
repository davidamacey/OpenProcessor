"""An ICS text becomes the rows ``calendar_events`` stores: plain, all-day, zoned, repeating and hostile entries."""

from __future__ import annotations

import datetime as dt

import pytest

from src.services.library.calendar import ics


NOW = dt.datetime(2026, 11, 24, 9, 0, tzinfo=dt.UTC)
WINDOW = (dt.date(2024, 1, 1), dt.date(2027, 12, 31))


def _calendar(*entries: str, head: str = '') -> bytes:
    body = '\r\n'.join(entries)
    return (
        f'BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//test//EN\r\n{head}{body}\r\nEND:VCALENDAR\r\n'
    ).encode()


def _event(uid: str, *lines: str) -> str:
    return '\r\n'.join(
        ['BEGIN:VEVENT', f'UID:{uid}', 'DTSTAMP:20260101T000000Z', *lines, 'END:VEVENT']
    )


def _parse(data: bytes, *, keep: bool = False) -> ics.Feed:
    return ics.parse(data, window=WINDOW, keep_description=keep, now=NOW)


def test_a_timed_entry_in_a_zone_is_an_instant_with_its_zone() -> None:
    feed = _parse(
        _calendar(
            _event(
                'a1',
                'SUMMARY:Dinner',
                'LOCATION:Lisbon',
                'DTSTART;TZID=Europe/Lisbon:20250614T200000',
                'DTEND;TZID=Europe/Lisbon:20250614T223000',
            )
        )
    )
    (row,) = feed.rows
    assert row['external_id'] == 'a1'
    assert row['recurring_event_id'] is None
    assert row['start_at'] == dt.datetime(2025, 6, 14, 19, 0, tzinfo=dt.UTC)
    assert row['end_at'] == dt.datetime(2025, 6, 14, 21, 30, tzinfo=dt.UTC)
    assert row['time_zone'] == 'Europe/Lisbon'
    assert (row['summary'], row['location_text']) == ('Dinner', 'Lisbon')
    assert (row['start_date'], row['end_date']) == (None, None)


def test_an_all_day_entry_is_a_date_pair_with_an_exclusive_end() -> None:
    feed = _parse(
        _calendar(
            _event('d1', 'SUMMARY:Trip', 'DTSTART;VALUE=DATE:20250801', 'DTEND;VALUE=DATE:20250804')
        )
    )
    (row,) = feed.rows
    assert (row['start_date'], row['end_date']) == (dt.date(2025, 8, 1), dt.date(2025, 8, 4))
    assert (row['start_at'], row['end_at']) == (None, None)


def test_an_all_day_entry_with_no_end_lasts_one_day() -> None:
    (row,) = _parse(_calendar(_event('d2', 'DTSTART;VALUE=DATE:20250801'))).rows
    assert row['end_date'] == dt.date(2025, 8, 2)


def test_a_floating_time_is_read_in_the_calendar_zone() -> None:
    head = 'X-WR-TIMEZONE:Europe/Lisbon\r\n'
    feed = _parse(
        _calendar(_event('f1', 'DTSTART:20250614T200000', 'DTEND:20250614T210000'), head=head)
    )
    (row,) = feed.rows
    assert feed.time_zone == 'Europe/Lisbon'
    assert row['start_at'] == dt.datetime(2025, 6, 14, 19, 0, tzinfo=dt.UTC)
    assert row['time_zone'] == 'Europe/Lisbon'


def test_the_calendar_title_is_read() -> None:
    feed = _parse(_calendar(head='X-WR-CALNAME:Family\r\n'))
    assert feed.title == 'Family'
    assert feed.rows == []


def test_the_description_is_kept_only_when_the_setting_says_so() -> None:
    data = _calendar(
        _event('s1', 'SUMMARY:x', 'DESCRIPTION:secret words', 'DTSTART;VALUE=DATE:20250801')
    )
    assert _parse(data).rows[0]['description'] is None
    assert _parse(data, keep=True).rows[0]['description'] == 'secret words'


def test_attendees_organiser_and_links_are_never_read() -> None:
    data = _calendar(
        _event(
            'p1',
            'SUMMARY:Meeting',
            'DTSTART;VALUE=DATE:20250801',
            'ATTENDEE;CN=Bob:mailto:bob@example.org',
            'ORGANIZER:mailto:boss@example.org',
            'URL:https://meet.example.org/x',
        )
    )
    (row,) = _parse(data, keep=True).rows
    assert 'bob@example.org' not in repr(row)
    assert 'boss@example.org' not in repr(row)
    assert 'meet.example.org' not in repr(row)


def test_class_and_status_map_to_the_stored_words() -> None:
    data = _calendar(
        _event('v1', 'CLASS:PRIVATE', 'STATUS:TENTATIVE', 'DTSTART;VALUE=DATE:20250801'),
        _event('v2', 'CLASS:CONFIDENTIAL', 'DTSTART;VALUE=DATE:20250802'),
        _event('v3', 'DTSTART;VALUE=DATE:20250803'),
    )
    by_id = {r['external_id']: r for r in _parse(data).rows}
    assert (by_id['v1']['visibility'], by_id['v1']['status']) == ('private', 'tentative')
    assert by_id['v2']['visibility'] == 'confidential'
    assert (by_id['v3']['visibility'], by_id['v3']['status']) == ('default', 'confirmed')


def test_a_cancelled_entry_is_not_stored() -> None:
    data = _calendar(_event('c1', 'STATUS:CANCELLED', 'DTSTART;VALUE=DATE:20250801'))
    assert _parse(data).rows == []


def test_an_entry_outside_the_window_is_left_out() -> None:
    data = _calendar(
        _event('o1', 'DTSTART;VALUE=DATE:19990801'), _event('o2', 'DTSTART;VALUE=DATE:20250801')
    )
    assert [r['external_id'] for r in _parse(data).rows] == ['o2']


def test_a_weekly_entry_is_stored_as_its_occurrences_with_the_series_id() -> None:
    data = _calendar(
        _event(
            'w1',
            'SUMMARY:Class',
            'DTSTART;TZID=Europe/Lisbon:20250106T180000',
            'DTEND;TZID=Europe/Lisbon:20250106T190000',
            'RRULE:FREQ=WEEKLY;COUNT=3',
        )
    )
    rows = _parse(data).rows
    assert len(rows) == 3
    assert {r['recurring_event_id'] for r in rows} == {'w1'}
    assert len({r['external_id'] for r in rows}) == 3
    assert [r['start_at'].date() for r in rows] == [
        dt.date(2025, 1, 6),
        dt.date(2025, 1, 13),
        dt.date(2025, 1, 20),
    ]
    assert all(r['original_start'] == r['start_at'] for r in rows)


def test_an_excluded_and_a_moved_occurrence_are_as_the_calendar_says() -> None:
    data = _calendar(
        _event(
            'w2',
            'SUMMARY:Class',
            'DTSTART:20250106T180000Z',
            'DTEND:20250106T190000Z',
            'RRULE:FREQ=WEEKLY;COUNT=3',
            'EXDATE:20250113T180000Z',
        ),
        _event(
            'w2',
            'SUMMARY:Class moved',
            'RECURRENCE-ID:20250120T180000Z',
            'DTSTART:20250121T100000Z',
            'DTEND:20250121T110000Z',
        ),
    )
    rows = _parse(data).rows
    assert [(r['summary'], r['start_at'].day) for r in rows] == [('Class', 6), ('Class moved', 21)]


def test_a_yearly_all_day_entry_is_typed_birthday() -> None:
    data = _calendar(
        _event('b1', 'SUMMARY:Anna', 'DTSTART;VALUE=DATE:19900613', 'RRULE:FREQ=YEARLY'),
        _event('b2', 'SUMMARY:Camping', 'DTSTART;VALUE=DATE:20250801'),
    )
    rows = _parse(data).rows
    births = [r for r in rows if r['recurring_event_id'] == 'b1']
    assert {r['start_date'].year for r in births} == {2024, 2025, 2026, 2027}
    assert {r['event_type'] for r in births} == {'birthday'}
    assert [r['event_type'] for r in rows if r['external_id'] == 'b2'] == ['default']


@pytest.mark.parametrize('freq', ['SECONDLY', 'MINUTELY', 'HOURLY'])
def test_a_rule_finer_than_daily_is_skipped_and_counted(freq: str) -> None:
    data = _calendar(
        _event('x1', 'DTSTART:20160101T000000Z', f'RRULE:FREQ={freq}'),
        _event('x2', 'DTSTART;VALUE=DATE:20250801'),
    )
    feed = _parse(data)
    assert [r['external_id'] for r in feed.rows] == ['x2']
    assert feed.skipped == 1


def test_a_series_is_cut_at_the_per_series_cap_and_the_cut_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ics, 'MAX_PER_SERIES', 5)
    data = _calendar(_event('z1', 'DTSTART;VALUE=DATE:20240101', 'RRULE:FREQ=DAILY;COUNT=30'))
    feed = _parse(data)
    assert len(feed.rows) == 5
    assert feed.capped == 25


def test_the_row_cap_holds_over_many_series(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ics, 'MAX_ROWS', 4)
    data = _calendar(*(_event(f'm{i}', f'DTSTART;VALUE=DATE:2025010{i}') for i in range(1, 8)))
    feed = _parse(data)
    assert len(feed.rows) == 4
    assert feed.capped == 3


def test_a_rule_that_never_fires_gives_only_its_first_day_and_does_not_hang() -> None:
    data = _calendar(
        _event('n1', 'DTSTART;VALUE=DATE:20250101', 'RRULE:FREQ=YEARLY;BYMONTH=2;BYMONTHDAY=30')
    )
    assert [r['start_date'] for r in _parse(data).rows] == [dt.date(2025, 1, 1)]


def test_too_many_entries_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ics, 'MAX_ENTRIES', 2)
    data = _calendar(*(_event(f'e{i}', 'DTSTART;VALUE=DATE:20250101') for i in range(3)))
    with pytest.raises(ics.IcsError) as raised:
        _parse(data)
    assert raised.value.code == 'ics_too_large'


@pytest.mark.parametrize(
    'junk', [b'', b'not a calendar', b'BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\n', b'\x00\xff\xfe']
)
def test_a_text_that_is_not_a_calendar_is_refused_by_code(junk: bytes) -> None:
    with pytest.raises(ics.IcsError) as raised:
        _parse(junk)
    assert raised.value.code == 'ics_invalid'


def test_an_entry_with_no_start_is_left_out() -> None:
    data = _calendar(_event('q1', 'SUMMARY:no start'), _event('q2', 'DTSTART;VALUE=DATE:20250801'))
    assert [r['external_id'] for r in _parse(data).rows] == ['q2']
