"""A person's decision on a calendar match takes the lock on the event, like every other person's write (pending
the wave run: PostgreSQL 18).

Session A is an events run that holds the event (``FOR NO KEY UPDATE``, PostgreSQL 18 "The Locking Clause") and
then deletes it, which cascades the match away. The decision on a second session must wait for A (a plain
``UPDATE`` of the match row takes no lock on the event, so it did not) and, once A has committed, answer the
typed ``409`` instead of ``accepted`` for a row that no longer exists. Under READ COMMITTED (PostgreSQL 18
"Transaction Isolation") the statement after the lock sees A's commit.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
from db._library_people_seed import PeopleWorld, new_people_world
from library.test_calendar_events_db import Calendar, timed
from library.test_events_incremental import DAY1, _build, _burst, _events

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_events as events_repo
from src.db.repos.entities import lock_entities
from src.db.session import async_session_factory, project_tx
from src.services.library.calendar import matching


pytestmark = pytest.mark.db

WAIT_S = 1.5
DONE_S = 30


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _suggested_match(w: PeopleWorld) -> tuple[int, uuid.UUID]:
    _burst(w, 1, 12, DAY1)
    _build(w)
    [(event, _count)] = _events(w).items()
    calendar = Calendar(w)
    calendar.put(calendar.family, timed('a', 2))
    w.sql(
        'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, reasons, state) '
        "SELECT project_id, calendar_event_key, %s, 1, '{}'::jsonb, 'suggested' FROM calendar_events "
        'WHERE project_id = %s AND external_id = %s',
        event,
        w.project,
        'a',
    )
    [(match_id,)] = w.sql(
        'SELECT match_id FROM calendar_matches WHERE event_entity_key = %s', event
    )
    return event, match_id


def test_a_decision_waits_for_an_events_run_and_does_not_answer_for_a_deleted_event(
    w: PeopleWorld,
) -> None:
    event, match_id = _suggested_match(w)

    async def go() -> None:
        held = asyncio.Event()
        release = asyncio.Event()

        async def events_run() -> None:
            async with async_session_factory()() as session, project_tx(session, w.project):
                await lock_entities(session, [event])
                held.set()
                await release.wait()
                await events_repo.delete_entities(session, w.project, [event])

        async def decide() -> int | None:
            """The status of the refusal; ``None`` when the decision was answered."""
            async with async_session_factory()() as session:
                try:
                    await matching.decide(session, w.project, str(match_id), 'accepted')
                except RequestRejectedError as refused:
                    return refused.status_code
            return None

        async with asyncio.timeout(DONE_S), asyncio.TaskGroup() as group:
            group.create_task(events_run())
            await held.wait()
            waiting = group.create_task(decide())
            done, _ = await asyncio.wait({waiting}, timeout=WAIT_S)
            assert not done, 'the decision did not wait for the lock on the event'
            release.set()
            assert await waiting == 404

    with w.bound():
        asyncio.run(go())
    assert w.sql('SELECT 1 FROM calendar_matches WHERE match_id = %s', match_id) == []
