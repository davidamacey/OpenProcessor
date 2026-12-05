"""The events list and detail answers against a real PostgreSQL (pending the wave run): counts,
cover and chapters of the visible photos, kind, paging, the title words served from the data, and
the 404s."""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import uuid
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world
from sqlalchemy import event

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.library_create import EventsQuery
from src.services.curation.list_cursor import CursorError
from src.services.library import event_lists, events


pytestmark = pytest.mark.db

DAYS = (
    dt.datetime.combine(dt.date(2026, 6, 13), dt.time(10)),
    dt.datetime.combine(dt.date(2026, 6, 20), dt.time(10)),
    dt.datetime.combine(dt.date(2026, 6, 27), dt.time(10)),
)


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    world = new_people_world(pg)
    first = 1
    for day in DAYS:
        for n in range(12):
            at = day + dt.timedelta(minutes=n)
            world.sql(
                'UPDATE photo_state SET taken_local = %s, taken_utc = %s WHERE photo_key = %s',
                at, at, world.photo(first + n),
            )  # fmt: skip
        first += 12
    analyser = world.run(events.events_analyser)
    with world.bound():
        asyncio.run(
            events.build_window(
                world.project, analyser, events._full_window(), policy='store', home=None
            )
        )
    return world


def _list(w: PeopleWorld, **q: Any) -> Any:
    q.setdefault('notable', False)  # these three days are routine: the list shows every event here
    with w.bound():
        return w.run(lambda s: event_lists.list_events(s, w.project, EventsQuery(**q)))


def test_the_default_list_holds_only_the_events_that_stand_out(w: PeopleWorld) -> None:
    routine = _list(w, notable=True)
    assert (routine.events, routine.total) == ([], 0)
    assert _list(w, notable=False).total == 3


def test_the_list_is_newest_first_with_counts_covers_and_served_titles(w: PeopleWorld) -> None:
    page = _list(w)
    assert [c.start_local for c in page.events] == [
        '2026-06-27T10:00:00',
        '2026-06-20T10:00:00',
        '2026-06-13T10:00:00',
    ]
    assert (page.total, page.total_capped) == (3, False)
    assert {c.photo_count for c in page.events} == {12}
    assert all(
        c.cover_url and re.search(r'/thumbnail\?c=[0-9a-f]{12}$', c.cover_url) for c in page.events
    )
    assert [c.title for c in page.events] == [
        'Saturday, June 27, 2026',
        'Saturday, June 20, 2026',
        'Saturday, June 13, 2026',
    ]
    assert {c.kind for c in page.events} == {'event'}


def test_a_page_of_one_continues_with_the_cursor_and_ends(w: PeopleWorld) -> None:
    seen, cursor = [], None
    for _ in range(4):
        page = _list(w, limit=1, cursor=cursor)
        seen += [c.event_id for c in page.events]
        cursor = page.next_cursor
        if cursor is None:
            break
    assert len(seen) == len(set(seen)) == 3
    with pytest.raises(CursorError):
        _list(w, cursor='garbage')


def _statements(w: PeopleWorld, **q: Any) -> list[str]:
    q.setdefault(
        'notable', False
    )  # the routine days must reach the page reads, not the empty early return
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        seen.append(statement)

    async def read(session: Any) -> Any:
        engine = session.get_bind()
        event.listen(engine, 'before_cursor_execute', record)
        try:
            return await event_lists.list_events(session, w.project, EventsQuery(**q))
        finally:
            event.remove(engine, 'before_cursor_execute', record)

    with w.bound():
        w.run(read)
    return seen


def test_the_list_runs_the_same_statements_for_one_event_or_for_all_of_them(
    w: PeopleWorld,
) -> None:
    # No statement per event: the count and the covers are one grouped read for the page.
    one, three = _statements(w, limit=1), _statements(w, limit=3)
    assert len(one) == len(three)
    assert len(three) <= 14


def test_the_kind_narrows_the_list_and_a_filter_narrows_the_photos_it_counts(
    w: PeopleWorld,
) -> None:
    assert _list(w, kind='trip').events == []
    first_day = _list(w, taken_from='2026-06-13', taken_to='2026-06-13T23:59:59')
    assert [c.photo_count for c in first_day.events] == [12]


def test_the_detail_has_a_chapter_for_each_day_and_404_for_unknown(w: PeopleWorld) -> None:
    card = _list(w).events[0]

    def one(event_id: str) -> Any:
        with w.bound():
            return w.run(lambda s: event_lists.get_event(s, w.project, event_id))

    detail = one(card.event_id)
    assert [(c.photo_count, c.start_local[:10]) for c in detail.chapters] == [(12, '2026-06-27')]
    assert detail.meanings == []
    for bad in (str(uuid.uuid4()), 'nope'):
        with pytest.raises(RequestRejectedError) as raised:
            one(bad)
        assert raised.value.status_code == 404


def test_the_photos_of_an_event_are_paged_by_the_served_cursor_and_404_for_unknown(
    w: PeopleWorld,
) -> None:
    card = _list(w).events[0]

    def photos(event_id: str, cursor: str | None = None, limit: int = 5) -> Any:
        with w.bound():
            return w.run(
                lambda s: event_lists.list_event_photos(
                    s, w.project, event_id, cursor=cursor, limit=limit
                )
            )

    first = photos(card.event_id)
    second = photos(card.event_id, first.next_cursor)
    third = photos(card.event_id, second.next_cursor)
    assert (first.bucket, first.total, first.total_capped) == ('', 12, False)
    served = [p.image_id for p in [*first.photos, *second.photos, *third.photos]]
    assert len(served) == len(set(served)) == card.photo_count
    assert third.next_cursor is None
    for bad in (str(uuid.uuid4()), 'nope'):
        with pytest.raises(RequestRejectedError) as raised:
            photos(bad)
        assert raised.value.status_code == 404
