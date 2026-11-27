"""An event or trip a person touched keeps its identity when photos arrive late (pending the wave run:
PostgreSQL 18): ``pinned_among`` names the entities with a note or an accepted match, and the events job
never deletes one."""

from __future__ import annotations

import pytest
from db._library_people_seed import PeopleWorld, new_people_world
from library.test_calendar_events_db import Calendar, timed
from library.test_events_incremental import DAY1, DAY3, _build, _burst, _events

from src.db.repos import library_events as repo


pytestmark = pytest.mark.db


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


_ENTRY = (
    'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, reasons, state) '
    "SELECT %s, calendar_event_key, %s, 1, '{}'::jsonb, %s FROM calendar_events WHERE external_id = %s"
)


def _match(w: PeopleWorld, event: int, entry: str, state: str) -> None:
    w.sql(_ENTRY, w.project, event, state, entry)


def test_pinned_among_names_the_entities_with_a_note_or_an_accepted_match(w: PeopleWorld) -> None:
    _burst(w, 1, 12, DAY1)
    _burst(w, 100, 12, DAY3)
    _burst(w, 200, 12, DAY3.replace(day=20))
    _build(w)
    noted, matched, plain = sorted(_events(w))
    w.sql('UPDATE entity_state SET note = %s WHERE entity_key = %s', 'a note', noted)
    calendar = Calendar(w)
    calendar.put(calendar.family, timed('a', 2), timed('b', 3))
    _match(w, matched, 'a', 'accepted')
    _match(w, plain, 'b', 'suggested')
    assert w.run(lambda s: repo.pinned_among(s, [noted, matched, plain])) == {noted, matched}
    assert w.run(lambda s: repo.pinned_among(s, [plain])) == frozenset()
    assert w.run(lambda s: repo.pinned_among(s, [])) == frozenset()
