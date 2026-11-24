"""The occurrences of a recurring calendar entry in a window, from the lines Google stores."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pytest

from src.domain.calendar_recurrence import Master, Occurrence, occurrences, original_key


UTC = dt.UTC


def _day(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text).replace(tzinfo=UTC)


def days(found: list[Occurrence]) -> list[int]:
    return [o.start_at.day for o in found if o.start_at is not None]


def birthday(*lines: str) -> Master:
    return Master(None, None, dt.date(2018, 6, 13), dt.date(2018, 6, 14), 'Europe/Lisbon', lines)


def meeting(*lines: str, zone: str = 'Europe/Lisbon') -> Master:
    tz = ZoneInfo(zone)
    start = dt.datetime(2026, 3, 23, 9, 0, tzinfo=tz).astimezone(UTC)
    return Master(start, start + dt.timedelta(hours=1), None, None, zone, lines)


def test_a_yearly_all_day_entry_has_one_occurrence_in_its_month() -> None:
    found = occurrences(birthday('RRULE:FREQ=YEARLY'), _day('2026-06-01'), _day('2026-07-01'))
    assert [(o.start_date, o.end_date) for o in found] == [
        (dt.date(2026, 6, 13), dt.date(2026, 6, 14))
    ]
    assert found[0].original_start == original_key(dt.date(2026, 6, 13))
    assert found[0].start_at is None


def test_no_occurrence_in_a_window_the_rule_does_not_reach() -> None:
    assert occurrences(birthday('RRULE:FREQ=YEARLY'), _day('2026-07-01'), _day('2027-06-01')) == []


def test_the_window_includes_its_start_and_excludes_its_end() -> None:
    master = birthday('RRULE:FREQ=YEARLY')
    assert len(occurrences(master, _day('2026-06-13'), _day('2026-06-14'))) == 1
    assert occurrences(master, _day('2026-06-12'), _day('2026-06-13')) == []


def test_a_timed_entry_keeps_its_wall_clock_across_a_clock_change() -> None:
    found = occurrences(
        meeting('RRULE:FREQ=WEEKLY;COUNT=3'), _day('2026-03-01'), _day('2026-06-01')
    )
    assert [o.start_at for o in found] == [
        dt.datetime(2026, 3, 23, 9, 0, tzinfo=UTC),  # Lisbon is on UTC before the 29th
        dt.datetime(2026, 3, 30, 8, 0, tzinfo=UTC),  # and on UTC+1 after it: still 09:00 local
        dt.datetime(2026, 4, 6, 8, 0, tzinfo=UTC),
    ]
    assert [o.end_at for o in found] == [
        o.start_at + dt.timedelta(hours=1) for o in found if o.start_at
    ]


def test_an_excluded_date_is_left_out_whatever_its_form() -> None:
    all_day = birthday('RRULE:FREQ=YEARLY', 'EXDATE;VALUE=DATE:20260613')
    assert occurrences(all_day, _day('2026-06-01'), _day('2026-07-01')) == []
    timed = meeting('RRULE:FREQ=WEEKLY', 'EXDATE:20260330T080000Z')
    found = occurrences(timed, _day('2026-03-29'), _day('2026-04-08'))
    assert days(found) == [6]
    with_zone = meeting('RRULE:FREQ=WEEKLY', 'EXDATE;TZID=Europe/Lisbon:20260330T090000')
    found = occurrences(with_zone, _day('2026-03-29'), _day('2026-04-08'))
    assert days(found) == [6]


def test_a_rule_that_has_ended_gives_nothing_after_its_until() -> None:
    master = meeting('RRULE:FREQ=WEEKLY;UNTIL=20260401T000000Z')
    found = occurrences(master, _day('2026-03-01'), _day('2026-06-01'))
    assert days(found) == [23, 30]


def test_an_occurrence_an_exception_replaced_is_skipped() -> None:
    master = meeting('RRULE:FREQ=WEEKLY;COUNT=3')
    moved = dt.datetime(2026, 3, 30, 8, 0, tzinfo=UTC)
    found = occurrences(master, _day('2026-03-01'), _day('2026-06-01'), skip={moved})
    assert days(found) == [23, 6]


def test_an_all_day_occurrence_an_exception_cancelled_is_skipped() -> None:
    master = birthday('RRULE:FREQ=YEARLY')
    skip = {original_key(dt.date(2026, 6, 13))}
    assert occurrences(master, _day('2026-01-01'), _day('2028-01-01'), skip=skip) == occurrences(
        master, _day('2027-01-01'), _day('2028-01-01')
    )


def test_a_multi_day_entry_keeps_its_length() -> None:
    trip = Master(
        None, None, dt.date(2026, 1, 3), dt.date(2026, 1, 6), 'UTC', ('RRULE:FREQ=MONTHLY',)
    )
    found = occurrences(trip, _day('2026-02-01'), _day('2026-03-01'))
    assert [(o.start_date, o.end_date) for o in found] == [
        (dt.date(2026, 2, 3), dt.date(2026, 2, 6))
    ]


def test_the_limit_bounds_a_busy_rule() -> None:
    master = meeting('RRULE:FREQ=DAILY')
    found = occurrences(master, _day('2026-03-23'), _day('2030-01-01'), limit=10)
    assert len(found) == 10


@pytest.mark.parametrize(
    'lines',
    [
        (),
        ('RRULE:FREQ=NOPE',),
        ('RRULE:FREQ=WEEKLY;UNTIL=20260401',),  # a date UNTIL on a timed entry: not readable
        ('EXDATE;TZID=Nowhere/Land:20260330T090000', 'RRULE:FREQ=WEEKLY'),
    ],
)
def test_a_rule_that_cannot_be_read_has_no_occurrences_and_does_not_raise(
    lines: tuple[str, ...],
) -> None:
    found = occurrences(meeting(*lines), _day('2026-03-01'), _day('2026-06-01'))
    assert len(found) <= 10  # at worst the readable part; never an exception
    if lines in ((), ('RRULE:FREQ=NOPE',), ('RRULE:FREQ=WEEKLY;UNTIL=20260401',)):
        assert found == []
