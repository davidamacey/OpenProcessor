"""The window of an album of a calendar entry (a pure function of the entry's own fields)."""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass

import pytest

from src.domain.calendar_albums import (
    ALBUM_LEAD,
    ALBUM_TAIL,
    ALL_DAY_TAIL,
    MAX_TITLE_CHARS,
    MIN_ALBUM_PHOTOS,
    album_window,
    count_cap,
    during_entries,
    during_rule,
    frozen_rule,
    has_started,
    state_for,
    title_of,
)
from src.domain.calendar_matching import window_of


UTC = dt.UTC


def wall(year: int, month: int, day: int, hour: int = 0) -> dt.datetime:
    """A wall clock: the naive time a photo's ``taken_local`` holds."""
    return dt.datetime(year, month, day, hour, tzinfo=UTC).replace(tzinfo=None)


@dataclass(frozen=True)
class Entry:
    start_at: dt.datetime | None = None
    end_at: dt.datetime | None = None
    start_date: dt.date | None = None
    end_date: dt.date | None = None
    time_zone: str = 'UTC'


def test_a_timed_entry_reaches_two_hours_before_and_four_after_in_its_zone() -> None:
    entry = Entry(
        start_at=dt.datetime(2026, 6, 13, 16, 0, tzinfo=UTC),
        end_at=dt.datetime(2026, 6, 13, 20, 0, tzinfo=UTC),
        time_zone='Europe/Lisbon',  # UTC+1 in June: the wall clock is 17:00 to 21:00
    )
    assert album_window(entry) == (
        wall(2026, 6, 13, 15),
        wall(2026, 6, 14, 1),
    )


def test_an_all_day_entry_runs_from_midnight_to_four_in_the_day_after_its_last() -> None:
    one = Entry(start_date=dt.date(2026, 6, 13), end_date=dt.date(2026, 6, 14))
    assert album_window(one) == (wall(2026, 6, 13), wall(2026, 6, 14, 4))
    no_end = Entry(start_date=dt.date(2026, 6, 13))
    assert album_window(no_end) == album_window(one)


def test_a_multi_day_entry_keeps_its_first_midnight_and_its_last_day_tail() -> None:
    entry = Entry(start_date=dt.date(2026, 7, 1), end_date=dt.date(2026, 7, 8))  # 1 to 7 July
    assert album_window(entry) == (wall(2026, 7, 1), wall(2026, 7, 8, 4))


def test_an_entry_without_an_end_gets_the_hour_the_match_gives_it() -> None:
    entry = Entry(start_at=dt.datetime(2026, 6, 13, 10, 0, tzinfo=UTC))
    assert album_window(entry) == (wall(2026, 6, 13, 8), wall(2026, 6, 13, 15))


def test_a_zone_the_system_does_not_know_reads_as_utc() -> None:
    entry = Entry(start_at=dt.datetime(2026, 6, 13, 10, 0, tzinfo=UTC), time_zone='Not/AZone')
    assert album_window(entry) == (wall(2026, 6, 13, 8), wall(2026, 6, 13, 15))


def test_an_entry_with_no_start_has_no_window() -> None:
    assert album_window(Entry()) is None


def test_the_day_the_clock_changes_is_read_on_the_wall_clock() -> None:
    # Lisbon went from UTC+0 to UTC+1 on 2026-03-29 at 01:00 UTC: 12:00 UTC is 13:00 on the wall.
    entry = Entry(
        start_at=dt.datetime(2026, 3, 29, 12, 0, tzinfo=UTC),
        end_at=dt.datetime(2026, 3, 29, 14, 0, tzinfo=UTC),
        time_zone='Europe/Lisbon',
    )
    assert album_window(entry) == (wall(2026, 3, 29, 11), wall(2026, 3, 29, 19))


@pytest.mark.parametrize(
    'entry',
    [
        Entry(
            start_at=dt.datetime(2026, 6, 13, 9, tzinfo=UTC),
            end_at=dt.datetime(2026, 6, 13, 11, tzinfo=UTC),
        ),
        Entry(start_date=dt.date(2026, 6, 13), end_date=dt.date(2026, 6, 15)),
    ],
)
def test_the_album_window_contains_the_match_window_and_leaves_its_score_alone(
    entry: Entry,
) -> None:
    window = album_window(entry)
    assert window is not None
    lo, hi = window
    match = window_of(entry.start_at, entry.end_at, entry.start_date, entry.end_date, 'UTC')
    assert match is not None
    assert lo <= match[0]
    assert hi >= match[1]
    assert (match[0] - lo, hi - match[1]) in {
        (ALBUM_LEAD, ALBUM_TAIL),
        (dt.timedelta(0), ALL_DAY_TAIL),
    }


def test_a_title_is_the_summary_cut_to_eighty_characters() -> None:
    assert title_of('  Lisbon  ', wall(2026, 6, 13)) == 'Lisbon'
    assert len(title_of('x' * 200, wall(2026, 6, 13))) == MAX_TITLE_CHARS == 80
    assert title_of('  ', wall(2026, 6, 13, 9)) == '2026-06-13'


def test_the_entries_a_rule_follows_are_its_during_conditions_in_order_once_each() -> None:
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    rule = {
        'match': 'any',
        'rules': [
            {'field': 'calendar_event', 'op': 'during', 'value': [first, 'junk']},
            {'field': 'calendar_event', 'op': 'in', 'value': [str(uuid.uuid4())]},
            {
                'group': {
                    'match': 'all',
                    'rules': [
                        {'field': 'calendar_event', 'op': 'during', 'value': [second, first]}
                    ],
                }
            },
        ],
    }
    assert during_entries(rule) == [first, second]
    assert (
        during_entries(
            {'match': 'all', 'rules': [{'field': 'year', 'op': 'in', 'value': ['2020']}]}
        )
        == []
    )


def test_the_rule_of_an_album_is_one_during_condition_that_reads_back() -> None:
    entry = str(uuid.uuid4())
    assert during_entries(during_rule(entry)) == [entry]


def test_an_entry_has_started_by_its_instant_or_by_its_day_in_its_own_zone() -> None:
    now = dt.datetime(2026, 6, 13, 23, 30, tzinfo=UTC)
    assert has_started(Entry(start_at=now), now)
    assert not has_started(Entry(start_at=now + dt.timedelta(seconds=1)), now)
    # 23:30 UTC is already the 14th in Lisbon in summer (UTC+1) and in Tokyo, still the 13th in New York
    day = dt.date(2026, 6, 14)
    assert has_started(Entry(start_date=day, time_zone='Asia/Tokyo'), now)
    assert not has_started(Entry(start_date=day, time_zone='America/New_York'), now)
    assert not has_started(Entry(), now)


def test_the_state_of_a_new_album_follows_the_count_and_the_sources_threshold() -> None:
    assert MIN_ALBUM_PHOTOS == 8
    assert state_for(7, None) is None
    assert state_for(7, 3) is None  # a source's threshold never lowers the minimum
    assert state_for(8, None) == 'suggested'
    assert state_for(30, None) == 'suggested'
    assert state_for(19, 20) == 'suggested'
    assert state_for(20, 20) == 'saved'
    assert state_for(8, 1) == 'saved'


def test_only_as_many_photos_are_counted_as_the_decision_needs() -> None:
    assert count_cap(None) == MIN_ALBUM_PHOTOS
    assert count_cap(3) == MIN_ALBUM_PHOTOS
    assert count_cap(40) == 40


def test_the_frozen_rule_is_the_last_window_closed_just_before_its_end() -> None:
    rule = frozen_rule(wall(2026, 6, 13, 15), wall(2026, 6, 14, 1))
    (condition,) = rule['rules']
    assert (condition['field'], condition['op']) == ('taken_at', 'between')
    assert condition['value'] == ['2026-06-13T15:00:00.000000', '2026-06-14T00:59:59.999999']
