"""The window of ``GET {L}/calendar/events`` holds at most 800 days, both ends counted.

A client that lists a longer span splits it into windows of 800 days or fewer; the limit is part of the
route's contract, so its exact edge is pinned here (the wide refusal is in test_calendar_events_db.py).
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.library_calendar import CalendarEventsQuery
from src.services.library.calendar.events import MAX_WINDOW_DAYS, window_of


def _query(first: dt.date, days: int) -> CalendarEventsQuery:
    last = first + dt.timedelta(days=days - 1)
    return CalendarEventsQuery.model_validate({'from': first.isoformat(), 'to': last.isoformat()})


def test_the_limit_is_800_days() -> None:
    assert MAX_WINDOW_DAYS == 800


def test_a_window_of_800_days_counting_both_ends_is_listed() -> None:
    first = dt.date(2024, 1, 1)
    lo, hi, got_first, got_last = window_of(_query(first, 800))
    assert (got_first, got_last) == (first, first + dt.timedelta(days=799))
    assert hi - lo == dt.timedelta(days=800)


def test_a_window_of_801_days_is_a_400_that_names_the_limit() -> None:
    with pytest.raises(RequestRejectedError) as caught:
        window_of(_query(dt.date(2024, 1, 1), 801))
    assert caught.value.status_code == 400
    assert '800 days' in str(caught.value)
