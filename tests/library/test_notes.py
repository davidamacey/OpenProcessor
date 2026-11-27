"""A person's note on an event, trip or memory (database tier, pending the wave run).

The note is a claim over the entity: stored, read back, cleared and undone through the library's own undo,
kept by the rebuild of a memory, and never copied into the operation row that carries it.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from _exclusion_worlds import _sql
from _memories_world import bound, build, meanings_off, small_profile

from src.core.exceptions import RequestRejectedError
from src.db.repos import entity_words as words
from src.db.repos.gallery_state import create_machine_entity
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_create import (
    EventsQuery,
    LibrarySettingsPatch,
    MemoriesQuery,
    MemoryPatch,
)
from src.schemas.curation.library_today import EventPatch
from src.services.library import event_lists, events, notes, operations, settings
from src.services.library.memories import detail, edits
from src.services.record.human import RevisionConflictError


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

SECRET = 'Grandma kept the blue teapot'


@pytest.fixture(autouse=True)
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


def _generator(world: dict[str, Any]) -> int:
    _sql(
        world['pg'],
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('memories', 'notes-gen', "
        "'1', %s) ON CONFLICT DO NOTHING",
        'b' * 64,
    )
    return int(
        _sql(world['pg'], "SELECT analyser_id FROM analysers WHERE name = 'notes-gen'")[0][0]
    )


async def _entity(world: dict[str, Any], kind: str) -> str:
    """The wire id of a new entity of ``kind`` (a machine one: the note does not care who made it)."""
    async with async_session_factory()() as session, project_tx(session, world['project']):
        ref = await create_machine_entity(
            session, world['project'], kind, f'A {kind}', {'analyser_id': _generator(world)}
        )
    return ref.entity_id


async def _state(world: dict[str, Any], wire_id: str) -> words.NoteState:
    async with async_session_factory()() as session, project_tx(session, world['project']):
        target = await words.note_target(session, world['project'], uuid.UUID(wire_id))
        assert target is not None
        return (await words.notes_of(session, [target.entity_key]))[target.entity_key]


@pytest.mark.parametrize(
    ('kind', 'family'), [('event', 'event'), ('trip', 'event'), ('memory', 'memory')]
)
async def test_a_note_is_stored_read_back_cleared_and_undone(
    world: dict[str, Any], kind: str, family: str
) -> None:
    wire = await _entity(world, kind)
    start = await _state(world, wire)
    assert start.note is None
    await notes.set_note(world['project'], family, wire, f'  {SECRET}  ', start.revision)
    stored = await _state(world, wire)
    assert stored.note == SECRET
    await notes.set_note(world['project'], family, wire, '   ', stored.revision)
    cleared = await _state(world, wire)
    assert cleared.note is None
    async with async_session_factory()() as session:
        listed = await operations.list_operations(session, world['project'], cursor=None, limit=10)
    newest = next(o for o in listed.operations if o.kind == 'entity_note')
    assert newest.label == 'Cleared a note'
    await operations.undo_operation(world['project'], newest.op_id)
    assert (await _state(world, wire)).note == SECRET


async def test_a_note_at_the_limit_is_stored_and_one_character_more_is_refused(
    world: dict[str, Any],
) -> None:
    wire = await _entity(world, 'event')
    revision = (await _state(world, wire)).revision
    with pytest.raises(RequestRejectedError) as refused:
        await notes.set_note(world['project'], 'event', wire, 'x' * 2001, revision)
    assert refused.value.status_code == 422
    assert '2,000' in json.dumps(refused.value.detail)
    assert (await _state(world, wire)).note is None
    await notes.set_note(world['project'], 'event', wire, 'x' * 2000, revision)
    assert len((await _state(world, wire)).note or '') == 2000


@pytest.mark.parametrize('kind', ['person', 'album', 'place', 'keyword'])
async def test_an_entity_that_takes_no_note_is_refused(world: dict[str, Any], kind: str) -> None:
    wire = await _entity(world, kind)
    with pytest.raises(RequestRejectedError) as refused:
        await notes.set_note(world['project'], 'event', wire, 'a note', 0)
    assert refused.value.status_code == 422
    assert (await _state(world, wire)).note is None


async def test_an_id_of_the_other_family_or_of_nothing_is_not_found(world: dict[str, Any]) -> None:
    memory = await _entity(world, 'memory')
    for kind, wire in (('event', memory), ('event', str(uuid.uuid4())), ('memory', 'not-a-uuid')):
        with pytest.raises(RequestRejectedError) as refused:
            await notes.set_note(world['project'], kind, wire, 'a note', 0)
        assert refused.value.status_code == 404


async def test_a_stale_revision_is_refused_and_writes_nothing(world: dict[str, Any]) -> None:
    wire = await _entity(world, 'trip')
    revision = (await _state(world, wire)).revision
    await notes.set_note(world['project'], 'event', wire, 'first', revision)
    with pytest.raises(RevisionConflictError):
        await notes.set_note(world['project'], 'event', wire, 'second', revision)
    assert (await _state(world, wire)).note == 'first'


async def test_the_operation_row_names_the_collection_and_never_the_text(
    world: dict[str, Any],
) -> None:
    wire = await _entity(world, 'event')
    await notes.set_note(
        world['project'], 'event', wire, SECRET, (await _state(world, wire)).revision
    )
    rows = _sql(
        world['pg'],
        "SELECT params::text FROM label_operations WHERE project_id = %s AND kind = 'entity_note'",
        world['project'],
    )
    assert len(rows) == 1
    params = json.loads(rows[0][0])
    assert params['collection'] == wire
    assert params['note'] == 'set'
    assert 'teapot' not in rows[0][0]


async def test_a_rebuild_of_the_memory_keeps_the_note(world: dict[str, Any]) -> None:
    made = await build(world, 'on_this_day')
    assert made.created == 1
    ((wire,),) = _sql(
        world['pg'], "SELECT entity_id FROM entities WHERE kind = 'memory' AND project_id = %s",
        world['project'],
    )  # fmt: skip
    wire = str(wire)
    await notes.set_note(
        world['project'], 'memory', wire, SECRET, (await _state(world, wire)).revision
    )
    again = await build(world, 'on_this_day')
    assert (again.created, again.rebuilt) == (0, 1)
    assert (await _state(world, wire)).note == SECRET


async def _events(world: dict[str, Any]) -> list[str]:
    """The wire ids of the events the job makes of the eight photos of June 2019."""
    project = world['project']
    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await events.events_analyser(session)
    async with bound(world):
        await events.build_window(
            project, analyser, events._full_window(), policy='store', home=None
        )
        async with async_session_factory()() as session:
            page = await event_lists.list_events(session, project, EventsQuery(limit=10))
    assert page.events
    return [c.event_id for c in page.events]


async def _event(world: dict[str, Any], event_id: str) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await event_lists.get_event(session, world['project'], event_id)


async def _patch_event(world: dict[str, Any], event_id: str, **fields: Any) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await event_lists.patch_event(
            session, world['project'], event_id, EventPatch(**fields)
        )


async def test_the_event_answer_carries_its_note_and_revision_and_the_patch_changes_them(
    world: dict[str, Any],
) -> None:
    event_id = (await _events(world))[0]
    before = await _event(world, event_id)
    assert (before.note, before.note_suggestion) == (None, None)
    after = await _patch_event(world, event_id, note=SECRET, expected_revision=before.revision)
    assert after.note == SECRET
    assert after.revision > before.revision
    with pytest.raises(RevisionConflictError):
        await _patch_event(world, event_id, note='stale', expected_revision=before.revision)
    cleared = await _patch_event(world, event_id, note=None, expected_revision=after.revision)
    assert cleared.note is None
    assert (await _event(world, event_id)).note is None


def _entry(world: dict[str, Any], event_id: str, visibility: str) -> None:
    """An accepted calendar entry with a description for the event."""
    pg, project = world['pg'], world['project']
    ((event_key,),) = _sql(pg, 'SELECT entity_key FROM entities WHERE entity_id = %s', event_id)
    ((account,),) = _sql(
        pg,
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
        "VALUES (%s, 'ics_file', 'a', 'active') RETURNING account_key",
        project,
    )
    ((source,),) = _sql(
        pg,
        'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone) '
        "VALUES (%s, %s, 'c', 't', 'UTC') RETURNING source_key",
        project, account,
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO calendar_events (project_id, source_key, external_id, summary, description, '
        "time_zone, event_type, status, visibility, updated_at, start_at) VALUES (%s, %s, 'e', 'Party', "
        "'Bring a cake', 'UTC', 'default', 'confirmed', %s, now(), now())",
        project, source, visibility,
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
        "reasons, state) SELECT project_id, calendar_event_key, %s, 1, '{}'::jsonb, 'accepted' "
        'FROM calendar_events WHERE source_key = %s',
        event_key, source,
    )  # fmt: skip


async def _store_descriptions(world: dict[str, Any], *, on: bool) -> None:
    async with bound(world), async_session_factory()() as session:
        now = await settings.get_settings_wire(session, world['project'])
        await settings.patch_settings(
            session,
            world['project'],
            LibrarySettingsPatch(calendar_store_descriptions=on, expected_revision=now.revision),
        )


async def test_the_entry_description_is_offered_only_for_a_public_entry_an_unset_note_and_the_setting(
    world: dict[str, Any],
) -> None:
    event_id = (await _events(world))[0]
    _entry(world, event_id, 'default')
    assert (await _event(world, event_id)).note_suggestion is None  # the setting is off
    await _store_descriptions(world, on=True)
    shown = await _event(world, event_id)
    assert shown.note_suggestion == 'Bring a cake'
    written = await _patch_event(world, event_id, note='Ours', expected_revision=shown.revision)
    assert written.note_suggestion is None  # a note is there
    await _patch_event(world, event_id, note=None, expected_revision=written.revision)
    assert (await _event(world, event_id)).note_suggestion == 'Bring a cake'
    _sql(
        world['pg'],
        "UPDATE calendar_events SET visibility = 'private' WHERE project_id = %s",
        world['project'],
    )
    assert (await _event(world, event_id)).note_suggestion is None


async def _only_memory(world: dict[str, Any]) -> Any:
    async with bound(world), async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
    assert len(page.memories) == 1
    async with bound(world), async_session_factory()() as session:
        return await detail.get_memory(session, world['project'], page.memories[0].memory_id)


async def test_a_memory_patch_sets_and_clears_the_note_beside_its_other_fields(
    world: dict[str, Any],
) -> None:
    await build(world, 'on_this_day')
    memory = await _only_memory(world)
    assert memory.note is None
    async with bound(world):
        await edits.patch_memory(
            world['project'],
            memory.memory_id,
            MemoryPatch(title='Our June', note=SECRET, expected_revision=memory.revision),
        )
    noted = await _only_memory(world)
    assert (noted.title, noted.note) == ('Our June', SECRET)
    rows = _sql(
        world['pg'],
        "SELECT params::text FROM label_operations WHERE project_id = %s AND kind = 'memory_edit'",
        world['project'],
    )
    assert len(rows) == 1
    assert 'teapot' not in rows[0][0]
    assert json.loads(rows[0][0])['note'] == 'set'
    async with bound(world):
        await edits.patch_memory(
            world['project'],
            memory.memory_id,
            MemoryPatch(note=None, expected_revision=noted.revision),
        )
    assert (await _only_memory(world)).note is None
