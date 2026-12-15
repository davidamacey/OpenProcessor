"""The canary of notes on events, trips and memories (pending the wave run; needs PostgreSQL 18).

A marker is written as a note through the services the routes call (``event_lists.patch_event`` for an event,
``notes.set_note`` for a trip, ``edits.patch_memory`` for a memory), the library's ``vlm_titles`` is
``hosted_text_only`` with a fake model endpoint that records every request it is sent, a memory's title is built
again with the note in place, the sidecar rows and tags of the photos are made, and a write that violates the
note's check carries the marker in its row. Then every text, JSON, array and text-search column of the schemas is
scanned: the marker is in ``claims`` and ``entity_state`` and in the word index (the search by it finds the
collection), and nowhere else: no request to the model, no log line, no operation row, no job row, no event
payload, no sidecar value. After the library is erased it is nowhere.
"""

from __future__ import annotations

import io
import logging
import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest
import structlog
from _storage_seed import analyser
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from test_plate_text_canary import tables_matching

from src.core import logging as app_logging
from src.db.repos import entity_words as words
from src.db.repos.gallery_state import create_machine_entity
from src.db.repos.library_sidecars import sidecar_rows
from src.db.session import async_session_factory, project_tx
from src.domain.sidecar_tags import sidecar_tags
from src.schemas.curation.library_create import LibrarySettingsPatch, MemoriesQuery, MemoryPatch
from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.library import notes, search, settings
from src.services.library.meanings.document import LoadedSet
from src.services.library.memories import builder, detail, edits, titles


# the library tier's worlds live in tests/library
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))

from _exclusion_worlds import make_world  # path set on the line above
from _memories_world import NOW, bound, build, meanings_off, producer_of, small_profile
from _notes_world import event_of, events_of, patch_event


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

HOLDERS = {'public.claims', 'public.entity_state'}
"""Where a note may be stored: the claim that carries it and the folded row. The word index is an index, not a
column: the search by the marker proves it holds the words."""
TITLE = {'title': 'An afternoon out', 'subtitle': 'In the sun'}


class Labeler:
    """The fake model endpoint of the hosted title: it records every request it is sent."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def ask_json(self, system: str, user: str) -> dict[str, Any] | None:
        self.calls.append((system, user))
        return dict(TITLE)


@pytest.fixture
def world(pg: Any) -> dict[str, Any]:
    return make_world(pg)


@pytest.fixture
def log_text() -> Any:
    """Every log line the application renders while the test runs."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    structlog.reset_defaults()
    app_logging.configure_logging(json_logs=True, log_level='DEBUG')
    sink = io.StringIO()
    tap = logging.StreamHandler(sink)
    tap.setFormatter(root.handlers[0].formatter)
    root.addHandler(tap)
    yield sink
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.reset_defaults()


async def _memory(world: dict[str, Any]) -> Any:
    async with bound(world), async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
        return await detail.get_memory(session, world['project'], page.memories[0].memory_id)


async def _trip(world: dict[str, Any]) -> str:
    """A trip entity of the library (the events job made none from eight photos of one month)."""
    with psycopg.connect(world['pg'].conninfo('super'), autocommit=True) as conn:
        generator = analyser(conn, kind='memories', name='canary-generator')
    async with async_session_factory()() as session, project_tx(session, world['project']):
        ref = await create_machine_entity(
            session, world['project'], 'trip', 'A trip', {'analyser_id': generator}
        )
    return ref.entity_id


async def _revision(world: dict[str, Any], wire_id: str) -> int:
    async with async_session_factory()() as session, project_tx(session, world['project']):
        target = await words.note_target(session, world['project'], uuid.UUID(wire_id))
    assert target is not None
    return target.revision


async def _failing_write(world: dict[str, Any], marker: str) -> IntegrityError:
    """A note over the limit that ends in the marker, so the database's error could name the whole row."""
    async with async_session_factory()() as session, project_tx(session, world['project']):
        try:
            await session.execute(
                text("UPDATE entity_state SET note = :note WHERE kind = 'memory'"),
                {'note': 'x' * 2001 + marker},
            )
        except IntegrityError as exc:
            return exc
    msg = 'the failing write did not fail'
    raise AssertionError(msg)


def _holding(pg: Any, marker: str) -> set[str]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return tables_matching(conn, marker.upper())


async def test_a_note_is_in_the_record_and_the_word_index_and_nowhere_else(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch, log_text: Any
) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)
    labeler = Labeler()

    async def active() -> Labeler:
        return labeler

    monkeypatch.setattr(titles, 'active_labeler', active)
    project, pg = world['project'], world['pg']
    marker = f'canary{uuid.uuid4().hex[:14]}'
    line = f'Grandma kept the blue teapot, {marker}'

    # a note on an event, a trip and a memory, written the way the routes write it
    event_id = (await events_of(world))[0]
    await build(world, 'on_this_day')
    memory = await _memory(world)
    trip_id = await _trip(world)
    async with bound(world), async_session_factory()() as session:
        now = await settings.get_settings_wire(session, project)
        await settings.patch_settings(
            session,
            project,
            LibrarySettingsPatch(vlm_titles='hosted_text_only', expected_revision=now.revision),
        )
    seen = await event_of(world, event_id)
    await patch_event(world, event_id, note=line, expected_revision=seen.revision)
    await notes.set_note(project, 'event', trip_id, line, await _revision(world, trip_id))
    async with bound(world):
        await edits.patch_memory(
            project, memory.memory_id, MemoryPatch(note=line, expected_revision=memory.revision)
        )

    # the title of the memory is built again with the note in place, the hosted model being asked
    async with bound(world):
        await builder.build_kind(
            project,
            'on_this_day',
            producer_of('on_this_day'),
            loaded=LoadedSet(MeaningSetBody.model_construct(meanings=[]), 1),
            now=NOW,
            cancelled=lambda: False,
        )
    assert labeler.calls, 'the hosted model was never asked: the request check proves nothing'

    # the sidecar values of the photos, a read of the library's rows, and a failing write
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await sidecar_rows(session, world['keys'])
    tags = [
        sidecar_tags(
            taken_local=r.taken_local,
            taken_utc=r.taken_utc,
            lat=r.lat,
            lon=r.lon,
            altitude_m=r.altitude_m,
            title=r.title,
            caption=r.caption,
            keyword_paths=(),
            location_policy='store',
            origin=str(project),
        )
        for r in rows
    ]
    assert any(tags), 'no sidecar value was built: the sidecar check proves nothing'
    failure = await _failing_write(world, marker)
    logging.getLogger('canary.note').exception('note_write_failed', exc_info=failure)

    # the search by the marker finds the collections: the word index holds it
    async with bound(world), async_session_factory()() as session:
        found = await search.collections_found(session, project, marker)
    assert {c.kind for c in found} >= {'event', 'memory'}

    # where the marker is: the record and the folded row, nowhere else
    assert _holding(pg, marker) == HOLDERS
    assert marker not in str(labeler.calls).lower()
    assert marker not in log_text.getvalue().lower()
    assert log_text.getvalue().strip(), 'nothing was logged: the log check proves nothing'
    assert marker not in str(tags).lower()
    driver_error = failure.orig
    assert isinstance(driver_error, psycopg.Error), driver_error
    assert marker not in f'{driver_error} {driver_error.diag.message_detail}'

    # the library is erased: the marker is nowhere
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM projects WHERE id = %s', (project,))
    assert _holding(pg, marker) == set()
