"""Events with notes, for the tests of notes and of the search of collections (database tier, pending the
wave run): the events the job makes of the eight photos of June 2019 and the calls that read and change them."""

from __future__ import annotations

from typing import Any

from _memories_world import bound

from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_create import EventsQuery
from src.schemas.curation.library_today import EventPatch
from src.services.library import event_lists, events


async def events_of(world: dict[str, Any]) -> list[str]:
    """The wire ids of the events the job makes of the eight photos of June 2019."""
    project = world['project']
    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await events.events_analyser(session)
    async with bound(world):
        await events.build_window(
            project, analyser, events._full_window(), policy='store', home=None
        )
        async with async_session_factory()() as session:
            page = await event_lists.list_events(
                session, project, EventsQuery(limit=10, notable=False)
            )
    assert page.events
    return [c.event_id for c in page.events]


async def event_of(world: dict[str, Any], event_id: str) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await event_lists.get_event(session, world['project'], event_id)


async def patch_event(world: dict[str, Any], event_id: str, **fields: Any) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await event_lists.patch_event(
            session, world['project'], event_id, EventPatch(**fields)
        )
