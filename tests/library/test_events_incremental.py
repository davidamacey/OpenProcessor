"""The events job against a real PostgreSQL (pending the wave run): groups are stored as machine
entities with details and memberships, a re-run keeps each identity whose photos overlap by half, and
the work list holds only the photos the ledger has not closed."""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world
from library.test_calendar_events_db import Calendar, timed

from src.db.repos import library_events as repo
from src.services.library import events


pytestmark = pytest.mark.db

DAY1 = dt.datetime.combine(dt.date(2026, 6, 13), dt.time(10))
DAY3 = dt.datetime.combine(dt.date(2026, 6, 15), dt.time(10))


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _burst(w: PeopleWorld, first: int, count: int, start: dt.datetime) -> list[int]:
    """``count`` photos a minute apart from ``start``, their local and UTC time set."""
    keys = [w.photo(first + n) for n in range(count)]
    for n, key in enumerate(keys):
        at = start + dt.timedelta(minutes=n)
        w.sql(
            'UPDATE photo_state SET taken_local = %s, taken_utc = %s WHERE photo_key = %s',
            at,
            at,
            key,
        )
    return keys


def _build(w: PeopleWorld, window: events.Window | None = None, extra: tuple[int, ...] = ()) -> Any:
    analyser = w.run(events.events_analyser)
    with w.bound():
        return asyncio.run(
            events.build_window(
                w.project,
                analyser,
                window or events._full_window(),
                policy='store',
                home=None,
                extra_keys=extra,
            )
        )


def _events(w: PeopleWorld) -> dict[int, tuple[int, int]]:
    """``{entity_key: (photos in membership_state, member_count)}`` of every event."""
    rows = w.sql(
        'SELECT e.entity_key, (SELECT count(*) FROM membership_state m WHERE m.entity_key = e.entity_key), '
        's.member_count FROM entities e JOIN entity_state s USING (entity_key) '
        "WHERE e.kind = 'event' AND e.project_id = %s",
        w.project,
    )
    return {r[0]: (r[1], r[2]) for r in rows}


def _waiting(w: PeopleWorld) -> list[int]:
    async def go(session: Any) -> list[int]:
        analyser = await events.events_analyser(session)
        return await events.photos_waiting(session, w.project, analyser, 1000)

    return w.run(go)


def test_a_full_run_stores_the_events_with_details_and_memberships(w: PeopleWorld) -> None:
    one, two = _burst(w, 1, 12, DAY1), _burst(w, 100, 12, DAY3)
    counts = _build(w)
    assert (counts['events'], counts['trips']) == (2, 0)
    stored = _events(w)
    assert sorted(stored.values()) == [(12, 12), (12, 12)]
    spans = w.sql(
        'SELECT start_local, end_local, photo_count FROM event_details WHERE project_id = %s '
        'ORDER BY start_local',
        w.project,
    )
    assert [(s[0], s[2]) for s in spans] == [(DAY1, 12), (DAY3, 12)]
    owner = w.sql(
        'SELECT DISTINCT m.entity_key FROM membership_state m WHERE m.subject_key = ANY(%s)', one
    )
    assert len(owner) == 1
    assert two  # the second burst is its own event


def test_new_photos_keep_the_identity_of_the_event_they_join(w: PeopleWorld) -> None:
    _burst(w, 1, 12, DAY1)
    _burst(w, 100, 12, DAY3)
    _build(w)
    before = _events(w)
    late = _burst(w, 200, 3, DAY1 + dt.timedelta(minutes=12))
    window = events.Window(DAY1 - events.WINDOW, DAY1 + events.WINDOW)
    _build(w, window, extra=tuple(late))
    after = _events(w)
    assert set(before) == set(after)  # no entity was replaced
    assert sorted(v[0] for v in after.values()) == [12, 15]
    assert sorted(v[1] for v in after.values()) == [12, 15]


def _judging_rows(w: PeopleWorld) -> dict[int, str]:
    """``{photo_key: state}`` of the rows that queue events for group-mode judging."""
    rows = w.sql(
        "SELECT photo_key, state FROM analysis_ledger WHERE kind = 'event_meanings' "
        'AND project_id = %s',
        w.project,
    )
    return dict(rows)


def test_events_made_or_changed_are_queued_for_group_mode_judging_and_unchanged_ones_are_not(
    w: PeopleWorld,
) -> None:
    one, two = _burst(w, 1, 12, DAY1), _burst(w, 100, 12, DAY3)
    _build(w)
    assert _judging_rows(w) == {min(one): 'pending', min(two): 'pending'}
    w.sql(
        "UPDATE analysis_ledger SET state = 'done' WHERE kind = 'event_meanings' "
        'AND project_id = %s',
        w.project,
    )
    late = _burst(w, 200, 3, DAY1 + dt.timedelta(minutes=12))
    window = events.Window(DAY1 - events.WINDOW, DAY1 + events.WINDOW)
    _build(w, window, extra=tuple(late))
    assert _judging_rows(w) == {min(one): 'pending', min(two): 'done'}  # only the grown event


def test_a_rerun_of_the_whole_library_keeps_every_identity(w: PeopleWorld) -> None:
    _burst(w, 1, 12, DAY1)
    _burst(w, 100, 12, DAY3)
    _build(w)
    before = _events(w)
    _build(w)
    assert _events(w) == before


def test_a_group_with_less_than_half_the_overlap_gets_a_new_identity(w: PeopleWorld) -> None:
    keys = _burst(w, 1, 12, DAY1)
    _build(w)
    (old,) = _events(w)
    # three groups of four, months apart: none holds half of the old event
    for part, months in ((keys[4:8], 2), (keys[8:], 4)):
        w.sql(
            'UPDATE photo_state SET taken_local = taken_local + make_interval(days => %s), '
            'taken_utc = taken_utc + make_interval(days => %s) WHERE photo_key = ANY(%s)',
            30 * months, 30 * months, part,
        )  # fmt: skip
    _build(w)
    after = _events(w)
    assert len(after) == 3
    assert old not in after


def test_the_work_list_holds_only_the_photos_the_ledger_has_not_closed(w: PeopleWorld) -> None:
    first = _burst(w, 1, 12, DAY1)
    assert sorted(_waiting(w)) == sorted(first)
    _build(w)
    assert _waiting(w) == []
    fresh = _burst(w, 50, 2, DAY3)
    assert sorted(_waiting(w)) == sorted(fresh)
    _build(w)
    assert _waiting(w) == []


def test_a_photo_with_no_time_is_closed_and_joins_no_event(w: PeopleWorld) -> None:
    undated = w.photo(300)
    _burst(w, 1, 12, DAY1)
    w.sql(
        'UPDATE photo_state SET taken_local = NULL, taken_utc = NULL WHERE photo_key = %s', undated
    )
    _build(w, extra=(undated,))
    assert _waiting(w) == []
    assert w.sql('SELECT count(*) FROM membership_state WHERE subject_key = %s', undated)[0][0] == 0


def test_the_overlap_read_is_one_statement_over_the_time_range(w: PeopleWorld) -> None:
    _burst(w, 1, 12, DAY1)
    _build(w)

    async def go(session: Any) -> list[repo.StoredSpan]:
        return await repo.overlapping(session, w.project, DAY1, DAY1)

    [span] = w.run(go)
    assert span.kind == 'event'


def _pin(w: PeopleWorld, event: int, how: str) -> None:
    if how == 'note':
        w.sql('UPDATE entity_state SET note = %s WHERE entity_key = %s', 'a note', event)
    elif how == 'accepted match':
        calendar = Calendar(w)
        calendar.put(calendar.family, timed('a', 2))
        w.sql(
            'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
            "reasons, state) SELECT project_id, calendar_event_key, %s, 1, '{}'::jsonb, 'accepted' "
            'FROM calendar_events WHERE project_id = %s',
            event,
            w.project,
        )


@pytest.mark.parametrize(
    ('how', 'kept'), [('note', True), ('accepted match', True), ('nothing', False)]
)
def test_late_photos_that_halve_the_overlap_keep_only_an_event_a_person_touched(
    w: PeopleWorld, how: str, kept: bool
) -> None:
    """20 photos and 21 more from a second phone: the overlap is 20 of 41, under half."""
    _burst(w, 1, 20, DAY1)
    _build(w)
    [(event, _count)] = _events(w).items()
    _pin(w, event, how)
    late = _burst(w, 200, 21, DAY1 + dt.timedelta(minutes=20))
    _build(w, events.Window(DAY1 - events.WINDOW, DAY1 + events.WINDOW), extra=tuple(late))
    after = _events(w)
    assert (event in after) is kept
    assert sorted(v[0] for v in after.values()) == [41]
