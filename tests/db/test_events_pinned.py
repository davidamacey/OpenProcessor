"""An event or trip a person touched keeps its identity when photos arrive late (pending the wave run:
PostgreSQL 18): ``pinned_among`` names the entities with a note or an accepted match, and the events job
never deletes one."""

from __future__ import annotations

import asyncio
import datetime as dt

import pytest
from db._library_people_seed import PeopleWorld, new_people_world
from library.test_calendar_events_db import Calendar, timed
from library.test_events_incremental import DAY1, DAY3, _build, _burst, _events

from src.db.repos import library_events as repo
from src.services.library import events, notes


pytestmark = pytest.mark.db


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


_ENTRY = (
    'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, reasons, state, '
    "decided_by) SELECT project_id, calendar_event_key, %s, 1, '{}'::jsonb, %s, %s FROM calendar_events "
    'WHERE project_id = %s AND external_id = %s'
)


def _match(
    w: PeopleWorld, event: int, entry: str, state: str, decided_by: str | None = None
) -> None:
    w.sql(_ENTRY, event, state, decided_by, w.project, entry)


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


def test_a_match_the_machine_accepted_pins_nothing_but_the_persons_does(w: PeopleWorld) -> None:
    _burst(w, 1, 12, DAY1)
    _burst(w, 100, 12, DAY3)
    _burst(w, 200, 12, DAY3.replace(day=20))
    _build(w)
    by_machine, by_person, old = sorted(_events(w))
    calendar = Calendar(w)
    calendar.put(calendar.family, timed('a', 2), timed('b', 3), timed('c', 4))
    _match(w, by_machine, 'a', 'accepted', 'auto')
    _match(w, by_person, 'b', 'accepted', 'person')
    _match(
        w, old, 'c', 'accepted'
    )  # decided before decided_by was recorded: only a person could accept
    pinned = w.run(lambda s: repo.pinned_among(s, [by_machine, by_person, old]))
    assert pinned == {by_person, old}


def test_a_rejected_match_pins_its_event_so_the_matcher_cannot_suggest_the_pair_again(
    w: PeopleWorld,
) -> None:
    """A rejection is the person's decision on the pair; deleting the event cascades the row away and the
    matcher would offer the same pair again under the new key."""
    _burst(w, 1, 20, DAY1)
    _build(w)
    [(event, _count)] = _events(w).items()
    calendar = Calendar(w)
    calendar.put(calendar.family, timed('a', 2))
    _match(w, event, 'a', 'rejected', 'person')
    assert w.run(lambda s: repo.pinned_among(s, [event])) == {event}
    late = _burst(w, 200, 21, DAY1 + dt.timedelta(minutes=20))
    _build(w, _window(DAY1), extra=tuple(late))
    assert event in _events(w)
    assert w.sql('SELECT state FROM calendar_matches WHERE event_entity_key = %s', event) == [
        ('rejected',)
    ]


def _window(day: dt.datetime) -> events.Window:
    return events.Window(day - events.WINDOW, day + events.WINDOW)


def _memory_of(w: PeopleWorld, subject: int, state: str = 'suggested') -> int:
    """A memory entity in ``state`` whose generator facts name ``subject`` (an event or trip key), by the
    subject text and by the typed reference."""
    key = w.sql(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'memory') RETURNING entity_key",
        w.project,
    )[0][0]
    w.sql(
        'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
        'title_source, reasons, generator_version, analyser_id, event_entity_key) '
        "SELECT %s, %s, 'event', %s, %s, 1, 'template', jsonb_build_object('subject', %s::text), 'v', "
        'analyser_id, %s FROM analysers LIMIT 1',
        key,
        w.project,
        DAY1.date(),
        DAY1.date(),
        subject,
        subject,
    )
    w.sql(
        'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at) '
        "VALUES (%s, %s, 'memory', %s, 0, now())",
        key,
        w.project,
        state,
    )
    return key


def _claim_on(w: PeopleWorld, entity: int) -> None:
    w.sql(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, subject_entity_key) '
        "VALUES (%s, 'human', 'p', 'entity_named', 'entity', %s)",
        w.project,
        entity,
    )


def _held(w: PeopleWorld, entity: int) -> set[int]:
    return {
        r[0] for r in w.sql('SELECT subject_key FROM entity_edges WHERE entity_key = %s', entity)
    }


def _no_photo_in_two_events_or_trips(w: PeopleWorld) -> None:
    doubled = w.sql(
        'SELECT e.subject_key FROM entity_edges e JOIN entities n USING (entity_key) '
        "WHERE n.project_id = %s AND n.kind IN ('event', 'trip') AND e.subject_kind = 'photo' "
        'GROUP BY e.subject_key, n.kind HAVING count(*) > 1',
        w.project,
    )
    assert doubled == []


def test_late_photos_keep_a_noted_event_with_its_note_its_match_and_its_memory(
    w: PeopleWorld,
) -> None:
    noted_burst, plain_burst = _burst(w, 1, 20, DAY1), _burst(w, 100, 20, DAY3)
    _build(w)
    by_photo = {
        p: k
        for k, p in w.sql(
            "SELECT entity_key, min(subject_key) FROM entity_edges WHERE subject_kind = 'photo' "
            'AND entity_key = ANY(%s) GROUP BY entity_key',
            list(_events(w)),
        )
    }
    noted, plain = by_photo[min(noted_burst)], by_photo[min(plain_burst)]
    w.sql('UPDATE entity_state SET note = %s WHERE entity_key = %s', 'a note', noted)
    calendar = Calendar(w)
    calendar.put(calendar.family, timed('a', 2))
    _match(w, noted, 'a', 'accepted')
    memory = _memory_of(w, noted)
    late = _burst(w, 200, 21, DAY1 + dt.timedelta(minutes=20)) + _burst(
        w, 300, 21, DAY3 + dt.timedelta(minutes=20)
    )
    counts = _build(w, events.Window(DAY1 - events.WINDOW, DAY3 + events.WINDOW), extra=tuple(late))
    after = _events(w)
    assert after[noted] == (41, 41)  # the pinned event is the same entity with the late photos
    assert plain not in after  # 20 of 41 photos is under half: deleted and made again, as before
    assert len(after) == 2
    assert counts['pinned_kept'] == 0
    assert w.sql('SELECT note FROM entity_state WHERE entity_key = %s', noted) == [('a note',)]
    assert w.sql(
        'SELECT event_entity_key, state FROM calendar_matches WHERE project_id = %s', w.project
    ) == [(noted, 'accepted')]
    assert w.sql(
        "SELECT (reasons->>'subject')::bigint FROM memory_details WHERE entity_key = %s", memory
    ) == [(noted,)]
    _no_photo_in_two_events_or_trips(w)


def test_two_noted_events_merged_by_late_photos_are_both_kept_with_their_own_photos(
    w: PeopleWorld,
) -> None:
    _burst(w, 1, 12, DAY1)
    # more than the same-day merge gap (``SAME_DAY_MERGE_GAP``, 4 h) after the first burst ends, so only the
    # late photos below join the two
    _burst(w, 100, 12, DAY1 + dt.timedelta(hours=4, minutes=30))
    _build(w)
    first, second = sorted(_events(w))
    for key in (first, second):
        w.sql('UPDATE entity_state SET note = %s WHERE entity_key = %s', f'note {key}', key)
    own = {k: _held(w, k) for k in (first, second)}
    late = [w.photo(200 + n) for n in range(9)]
    for n, key in enumerate(late):
        at = DAY1 + dt.timedelta(minutes=37 + 28 * n)
        w.sql(
            'UPDATE photo_state SET taken_local = %s, taken_utc = %s WHERE photo_key = %s',
            at,
            at,
            key,
        )
    counts = _build(w, _window(DAY1), extra=tuple(late))
    assert set(_events(w)) == {first, second}  # neither was deleted
    assert counts['pinned_kept'] == 1
    assert _held(w, first) == own[first] | set(
        late
    )  # the lower key wins the tie and takes the late photos
    assert _held(w, second) == own[second]
    _no_photo_in_two_events_or_trips(w)
    assert w.sql(
        'SELECT note FROM entity_state WHERE entity_key = ANY(%s) ORDER BY entity_key',
        [first, second],
    ) == [(f'note {first}',), (f'note {second}',)]


def test_a_noted_event_none_of_whose_photos_is_in_the_window_keeps_its_edges(
    w: PeopleWorld,
) -> None:
    gone = _burst(w, 1, 12, DAY1)
    _build(w)
    [(noted, _count)] = _events(w).items()
    w.sql('UPDATE entity_state SET note = %s WHERE entity_key = %s', 'kept', noted)
    w.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = ANY(%s)', gone)
    counts = _build(w, _window(DAY1))
    assert counts['pinned_kept'] == 1
    assert noted in _events(w)
    assert len(w.sql('SELECT 1 FROM entity_edges WHERE entity_key = %s', noted)) == 12


def _person_note(w: PeopleWorld, event: int, note: str | None) -> None:
    """The note set or cleared through the person's path (``notes.set_note``), so it writes its claim."""
    ((wire_id, revision),) = w.sql(
        'SELECT e.entity_id, s.revision FROM entities e JOIN entity_state s USING (entity_key) '
        'WHERE e.entity_key = %s',
        event,
    )
    with w.bound():
        asyncio.run(notes.set_note(w.project, 'event', str(wire_id), note, revision))


def test_an_event_whose_note_was_cleared_keeps_its_claims_and_so_its_identity(
    w: PeopleWorld,
) -> None:
    """The claims stay (the log is append-only), so the delete of a re-keyed event would be refused by
    ``claims_append_only`` and fail every run: any claim row, live or withdrawn, pins the event."""
    _burst(w, 1, 20, DAY1)
    _build(w)
    [(event, _count)] = _events(w).items()
    _person_note(w, event, 'x')
    _person_note(w, event, None)
    assert w.sql('SELECT note FROM entity_state WHERE entity_key = %s', event) == [(None,)]
    assert w.run(lambda s: repo.pinned_among(s, [event])) == {event}
    late = _burst(w, 200, 21, DAY1 + dt.timedelta(minutes=20))
    counts = _build(w, _window(DAY1), extra=tuple(late))
    assert event in _events(w)
    assert counts['pinned_kept'] == 0
    assert _held(w, event) >= set(late)
    _no_photo_in_two_events_or_trips(w)


def test_the_event_a_saved_memory_or_a_memory_with_a_claim_names_is_pinned(w: PeopleWorld) -> None:
    for n, day in enumerate((DAY1, DAY3, DAY3.replace(day=20), DAY3.replace(day=25))):
        _burst(w, 100 * n + 1, 12, day)
    _build(w)
    saved, claimed, suggested, bare = sorted(_events(w))
    _memory_of(w, saved, 'saved')
    _claim_on(w, _memory_of(w, claimed, 'suggested'))
    _memory_of(w, suggested, 'suggested')
    assert w.run(lambda s: repo.pinned_among(s, [saved, claimed, suggested, bare])) == {
        saved,
        claimed,
    }


def test_an_events_re_key_does_not_orphan_a_saved_event_memory(w: PeopleWorld) -> None:
    """Without the pin, 20 of the 41 photos an event holds after late photos are under half, so the event is
    deleted and made again under a new key, and the saved memory would name an event that is gone."""
    first_burst, second_burst = _burst(w, 1, 20, DAY1), _burst(w, 100, 20, DAY3)
    _build(w)
    by_photo = {
        p: k
        for k, p in w.sql(
            "SELECT entity_key, min(subject_key) FROM entity_edges WHERE subject_kind = 'photo' "
            'AND entity_key = ANY(%s) GROUP BY entity_key',
            list(_events(w)),
        )
    }
    named, other = by_photo[min(second_burst)], by_photo[min(first_burst)]
    memory = _memory_of(w, named, 'saved')
    late = _burst(w, 200, 21, DAY1 + dt.timedelta(minutes=20)) + _burst(
        w, 300, 21, DAY3 + dt.timedelta(minutes=20)
    )
    _build(w, events.Window(DAY1 - events.WINDOW, DAY3 + events.WINDOW), extra=tuple(late))
    after = _events(w)
    assert named in after
    assert other not in after  # the unpinned one is re-keyed as before
    assert w.sql('SELECT event_entity_key FROM memory_details WHERE entity_key = %s', memory) == [
        (named,)
    ]
