"""What the calendar album tests against a database share (pending the wave run): calendar entries written
beside the eight-photo library of ``_exclusion_worlds`` (June 2019, one photo a day at noon, Ana on the first
two, Bo on the third), and the calls that make, read and list an album as a request does."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from _exclusion_worlds import _sql
from _memories_world import bound

from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_today import CalendarAlbumCreate
from src.services.library import query
from src.services.library.calendar import albums


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

UTC = dt.UTC
FAR = dt.datetime(2099, 1, 1, tzinfo=UTC)
JUNE_FIRST = dt.datetime(2019, 6, 1, 10, tzinfo=UTC)
JUNE_EIGHTH = dt.datetime(2019, 6, 8, 18, tzinfo=UTC)


def source(world: dict[str, Any], *, enabled: bool = True, title: str = 'Family') -> int:
    """A calendar of a new ICS account (UTC), switched on by default; returns ``source_key``."""
    pg, project = world['pg'], world['project']
    ((account,),) = _sql(
        pg,
        "INSERT INTO calendar_accounts (project_id, provider, display_name, status) "
        "VALUES (%s, 'ics_url', %s, 'active') RETURNING account_key",
        project, title,
    )  # fmt: skip
    ((key,),) = _sql(
        pg,
        'INSERT INTO calendar_sources (project_id, account_key, external_id, title, enabled, time_zone) '
        "VALUES (%s, %s, %s, %s, %s, 'UTC') RETURNING source_key",
        project, account, uuid.uuid4().hex, title, enabled,
    )  # fmt: skip
    return int(key)


def entry(
    world: dict[str, Any],
    source_key: int,
    summary: str,
    start: dt.datetime = JUNE_FIRST,
    end: dt.datetime = JUNE_EIGHTH,
    *,
    visibility: str = 'default',
    status: str = 'confirmed',
    event_type: str = 'default',
) -> tuple[int, str]:
    """A timed entry; returns ``(calendar_event_key, calendar_event_id)``."""
    ((key, entry_id),) = _sql(
        world['pg'],
        'INSERT INTO calendar_events (project_id, source_key, external_id, summary, start_at, end_at, '
        'time_zone, event_type, status, visibility, updated_at) '
        "VALUES (%s, %s, %s, %s, %s, %s, 'UTC', %s, %s, %s, now()) "
        'RETURNING calendar_event_key, calendar_event_id',
        world['project'], source_key, uuid.uuid4().hex, summary, start, end, event_type, status, visibility,
    )  # fmt: skip
    return int(key), str(entry_id)


def move(world: dict[str, Any], entry_key: int, start: dt.datetime, end: dt.datetime) -> None:
    _sql(
        world['pg'],
        'UPDATE calendar_events SET start_at = %s, end_at = %s WHERE calendar_event_key = %s',
        start, end, entry_key,
    )  # fmt: skip


async def run[T](world: dict[str, Any], fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """``fn`` in one project transaction of the bound library, as a service call opens it."""
    async with (
        bound(world),
        async_session_factory()() as session,
        project_tx(session, world['project']),
    ):
        return await fn(session)


async def serve[T](world: dict[str, Any], fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """``fn`` with a session that has no transaction (the service opens its own), the library bound."""
    async with bound(world), async_session_factory()() as session:
        return await fn(session)


async def make(world: dict[str, Any], entry_id: str, mode: str = 'sync') -> Any:
    return await serve(
        world,
        lambda s: albums.make_album(
            s,
            world['project'],
            CalendarAlbumCreate(calendar_event_id=entry_id, mode=mode),
        ),
    )


async def suggest(
    world: dict[str, Any], keys: list[int], auto: dict[int, int | None] | None = None
) -> list[int]:
    return await run(
        world,
        lambda s: albums.suggest_calendar_albums(
            s, world['project'], keys, auto_min_photos=auto or {}
        ),
    )


async def photos_of(world: dict[str, Any], album_id: str) -> set[int]:
    """The photo keys the album lists, read as a list is read: the filter ``smart_album``."""

    async def read(session: AsyncSession) -> set[int]:
        scope = await query.library_scope(session, world['project'], smart_albums=[album_id])
        spec = query.ListSpec(LibraryFilterSpec(smart_album=album_id))
        page = await query.page_keys(session, scope, spec, cursor=None, limit=500)
        return set(page.photo_keys)

    return await run(world, read)


def image_ids(world: dict[str, Any], *indexes: int) -> list[str]:
    """The wire ids of the photos at these positions of the library (June 1 is index 0)."""
    return [world['ids'][world['keys'][i]] for i in indexes]
