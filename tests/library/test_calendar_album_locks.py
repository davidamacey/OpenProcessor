"""The albums of calendar entries and the sync that deletes entries share one advisory lock (pending the wave
run: needs the test database).

An album row made while a sync deletes its entry would escape the freeze and end up naming a gone entry. So the
delete path (``freeze_albums_of``) and ``make_album`` both wait for whoever holds ``LIBRARY_CALENDAR_ALBUMS``.
Session A holds the lock in an open transaction; the call under test, on a second session, must not finish
until A commits.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest
from _calendar_album_world import entry, serve, source

from src.db.repos import calendar_albums as repo, library_calendar
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_today import CalendarAlbumCreate
from src.services.library.calendar import albums


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.db

WAIT_S = 1.5
DONE_S = 30


async def _blocked_until_commit(
    world: dict[str, Any], call: Callable[[AsyncSession], Awaitable[Any]]
) -> None:
    """``call`` on its own session while another session holds the lock: still waiting after ``WAIT_S``,
    finished once the holder commits."""
    holder = asyncio.Event()
    release = asyncio.Event()

    async def hold() -> None:
        async with async_session_factory()() as session, project_tx(session, world['project']):
            await repo.lock(session, world['project'])
            holder.set()
            await release.wait()

    async with asyncio.timeout(DONE_S), asyncio.TaskGroup() as group:
        group.create_task(hold())
        await holder.wait()
        waiting = group.create_task(serve(world, call))
        done, _ = await asyncio.wait({waiting}, timeout=WAIT_S)
        assert not done, 'the call did not wait for the lock'
        release.set()
        await waiting


def test_a_delete_of_entries_waits_for_the_album_lock(world: dict[str, Any]) -> None:
    src = source(world)
    entry(world, src, 'Trip')

    async def delete(session: AsyncSession) -> int:
        async with project_tx(session, world['project']):
            return await library_calendar.delete_events_not_in(session, world['project'], src, [])

    asyncio.run(_blocked_until_commit(world, delete))


def test_making_an_album_waits_for_the_album_lock(world: dict[str, Any]) -> None:
    _, entry_id = entry(world, source(world), 'Trip')

    asyncio.run(
        _blocked_until_commit(
            world,
            lambda s: albums.make_album(
                s, world['project'], CalendarAlbumCreate(calendar_event_id=entry_id, mode='sync')
            ),
        )
    )
