"""``memory_details.event_entity_key``: the event or trip a memory is made from, as a typed reference
(pending the wave run: PostgreSQL 18).

The build writes it for event and trip memories and leaves it null for every other kind; the revision's backfill
fills it from the stored subject; deleting the event sets it null and keeps the memory.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from typing import Any

import pytest


# the library tier's worlds live in tests/library
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))

from _exclusion_worlds import _sql, make_world  # path set on the line above
from _memories_world import bound, days, meanings_off, small_profile

from src.db.migrations.schema_0029 import changes
from src.services.library.memories import builder
from src.services.library.memories.candidate_types import span_facts
from src.services.library.memories.candidates import BuildContext, Candidate


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

NOW = dt.datetime(2020, 6, 4, 3, 0, tzinfo=dt.UTC)


@pytest.fixture
def world(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)
    return make_world(pg)


def _event_over_photos(world: dict[str, Any], kind: str, photos: list[int]) -> int:
    """An event or trip entity that holds ``photos`` (the way a candidate of its kind reads its pool)."""
    pg, project = world['pg'], world['project']
    key = _sql(
        pg,
        'INSERT INTO entities (project_id, kind) VALUES (%s, %s) RETURNING entity_key',
        project,
        kind,
    )[0][0]
    for photo in photos:
        _sql(
            pg,
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
            "VALUES (%s, %s, 'photo', %s, 'machine')",
            key,
            project,
            photo,
        )
    return int(key)


def _made_from(kind: str, entity: int) -> Any:
    async def produce(_session: Any, _ctx: BuildContext) -> list[Candidate]:
        day = dt.date(2019, 6, 1)
        end = day + dt.timedelta(days=3)
        return [
            Candidate(
                kind, f'{kind}:{entity}', day, end, 4, span_facts(day, end), entity_key=entity
            )
        ]

    return produce


def _reference(world: dict[str, Any], kind: str) -> list[tuple[Any, ...]]:
    return _sql(
        world['pg'],
        "SELECT d.event_entity_key, d.reasons->>'subject' FROM memory_details d "
        'WHERE d.project_id = %s AND d.kind = %s',
        world['project'],
        kind,
    )


async def test_the_build_writes_the_event_of_an_event_and_of_a_trip_memory(
    world: dict[str, Any],
) -> None:
    # a trip is an aggregate: it is made from photos no event memory already holds, so each has its own four
    event = _event_over_photos(world, 'event', world['keys'][:4])
    trip = _event_over_photos(world, 'trip', world['keys'][4:8])
    async with bound(world):
        for kind, entity in (('event', event), ('trip', trip)):
            result = await builder.build_kind(
                world['project'],
                kind,
                _made_from(kind, entity),
                loaded=None,
                now=NOW,
                cancelled=lambda: False,
            )
            assert result.created == 1
    assert _reference(world, 'event') == [(event, f'event:{event}')]
    assert _reference(world, 'trip') == [(trip, f'trip:{trip}')]


async def test_a_memory_of_another_kind_leaves_the_event_reference_null(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await builder.build_kind(
            world['project'], 'period', days((1, 4)), loaded=None, now=NOW, cancelled=lambda: False
        )
    assert [r[0] for r in _reference(world, 'period')] == [None]


async def test_deleting_the_event_keeps_the_memory_and_sets_the_reference_null(
    world: dict[str, Any],
) -> None:
    event = _event_over_photos(world, 'event', world['keys'][:4])
    async with bound(world):
        await builder.build_kind(
            world['project'],
            'event',
            _made_from('event', event),
            loaded=None,
            now=NOW,
            cancelled=lambda: False,
        )
    _sql(world['pg'], 'DELETE FROM entities WHERE entity_key = %s', event)
    assert _reference(world, 'event') == [(None, f'event:{event}')]


async def test_the_backfill_fills_the_reference_from_the_stored_subject(
    world: dict[str, Any],
) -> None:
    pg, project = world['pg'], world['project']
    keys = world['keys'][:4]
    event = _event_over_photos(world, 'event', keys)
    trip = _event_over_photos(world, 'trip', keys)
    analyser = _sql(pg, 'SELECT analyser_id FROM analysers LIMIT 1')[0][0]
    subjects = {
        'named_event': ('event', f'event:{event}'),
        'named_trip': ('trip', f'trip:{trip}'),
        'event_gone': ('event', 'event:999999999'),
        'wrong_kind': ('event', f'trip:{trip}'),
        'not_a_key': ('event', 'event:abc'),
        'other_kind': ('period', f'period:month:{dt.date(2019, 6, 1)}'),
    }
    made = {}
    for name, (kind, subject) in subjects.items():
        key = _sql(
            pg,
            "INSERT INTO entities (project_id, kind) VALUES (%s, 'memory') RETURNING entity_key",
            project,
        )[0][0]
        _sql(
            pg,
            'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
            "title_source, reasons, generator_version, analyser_id) VALUES (%s, %s, %s, '2019-06-01', "
            "'2019-06-02', 1, 'template', jsonb_build_object('subject', %s::text), 'v', %s)",
            key,
            project,
            kind,
            subject,
            analyser,
        )
        made[name] = key
    _sql(pg, changes.BACKFILL)
    found = dict(
        _sql(
            pg,
            'SELECT entity_key, event_entity_key FROM memory_details WHERE entity_key = ANY(%s)',
            list(made.values()),
        )
    )
    assert {name: found[key] for name, key in made.items()} == {
        'named_event': event,
        'named_trip': trip,
        'event_gone': None,
        'wrong_kind': None,
        'not_a_key': None,
        'other_kind': None,
    }
