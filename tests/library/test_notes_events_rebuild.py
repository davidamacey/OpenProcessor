"""A note on an event survives a full rebuild of the events with late photos (database tier, pending the wave
run): the event keeps its key and wire id and its note, though the late photos leave the old photos under half of
the new group (so the job would delete the event and make a new one, were it not pinned by the note)."""

from __future__ import annotations

from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world
from library.test_events_incremental import DAY1, _build, _burst, _events

from src.schemas.curation.library_today import EventPatch
from src.services.library import event_lists, events


pytestmark = pytest.mark.db


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _write_note(w: PeopleWorld, event_id: str, note: str) -> None:
    async def go(session: Any) -> None:
        shown = await event_lists.get_event(session, w.project, event_id)
        await event_lists.patch_event(
            session, w.project, event_id, EventPatch(note=note, expected_revision=shown.revision)
        )

    with w.bound():
        w.run(go)


def _event_id(w: PeopleWorld, key: int) -> str:
    return str(w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', key)[0][0])


def test_a_full_rebuild_with_late_photos_keeps_the_event_with_its_id_and_its_note(
    w: PeopleWorld,
) -> None:
    _burst(w, 1, 20, DAY1)
    _build(w)
    [(event, _count)] = _events(w).items()
    wire = _event_id(w, event)
    _write_note(w, wire, 'The first day at the lake')
    late = _burst(
        w, 200, 21, DAY1.replace(minute=20)
    )  # 20 of the 41 photos are the old ones: under half
    _build(w, events._full_window(), extra=tuple(late))
    assert _events(w) == {event: (41, 41)}
    assert _event_id(w, event) == wire
    assert w.sql('SELECT note FROM entity_state WHERE entity_key = %s', event) == [
        ('The first day at the lake',)
    ]
