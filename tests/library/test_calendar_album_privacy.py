"""An entry a sync turns private or cancelled never shows its title in an album (pending the wave run: needs the
test database).

A suggested or dismissed album of such an entry is deleted by the sync that changes it; a saved album stays (the
person kept it) but is served, and frozen, under the private title.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

import pytest
from _calendar_album_world import entry, make, run, serve, source, suggest
from _exclusion_worlds import _sql

from src.db.repos import library_calendar
from src.domain.calendar_words import PRIVATE_SUMMARY
from src.services.library import smart_albums
from src.services.library.calendar import albums


pytestmark = pytest.mark.db

SECRET = 'Surprise party for Ana'
_COLUMNS = 'external_id, summary, start_at, end_at, time_zone, event_type, status, visibility'


def _resync(world: dict[str, Any], key: int, **changes: Any) -> None:
    """The entry ``key`` written again by a sync, with ``changes`` (what the provider now says)."""
    (found,) = _sql(
        world['pg'], f'SELECT {_COLUMNS} FROM calendar_events WHERE calendar_event_key = %s', key
    )  # nosec B608  constant columns
    row = dict(zip(_COLUMNS.split(', '), found, strict=True)) | changes
    row['updated_at'] = dt.datetime.now(dt.UTC)
    (source_key,) = _sql(
        world['pg'], 'SELECT source_key FROM calendar_events WHERE calendar_event_key = %s', key
    )[0]
    asyncio.run(
        run(
            world,
            lambda s: library_calendar.upsert_events(s, world['project'], source_key, [row]),
        )
    )


def _titles(world: dict[str, Any]) -> list[tuple[str, str]]:
    return _sql(
        world['pg'],
        'SELECT state, title FROM smart_albums WHERE project_id = %s ORDER BY smart_album_key',
        world['project'],
    )


@pytest.mark.parametrize(
    'change', [{'visibility': 'private'}, {'visibility': 'confidential'}, {'status': 'cancelled'}]
)
def test_a_suggested_album_goes_when_its_entry_turns_private_or_cancelled(
    world: dict[str, Any], change: dict[str, str]
) -> None:
    key, _ = entry(world, source(world), SECRET)
    asyncio.run(suggest(world, [key]))
    assert _titles(world) == [('suggested', SECRET)]
    _resync(world, key, **change)
    assert _titles(world) == []


def test_a_dismissed_album_goes_too_and_another_entrys_album_stays(world: dict[str, Any]) -> None:
    src = source(world)
    key, _ = entry(world, src, SECRET)
    other, _ = entry(world, src, 'Weekend away')
    asyncio.run(suggest(world, [key, other]))
    (mine,) = _sql(
        world['pg'], 'SELECT smart_album_id FROM smart_albums WHERE calendar_event_key = %s', key
    )
    asyncio.run(serve(world, lambda s: albums.dismiss(s, world['project'], str(mine[0]))))
    _resync(world, key, visibility='private')
    assert _titles(world) == [('suggested', 'Weekend away')]


def test_a_saved_album_stays_but_is_served_under_the_private_title(world: dict[str, Any]) -> None:
    key, entry_id = entry(world, source(world), SECRET)
    album = asyncio.run(make(world, entry_id))
    assert album.title == SECRET
    _resync(world, key, visibility='private')
    again = asyncio.run(
        serve(
            world, lambda s: smart_albums.get_smart_album(s, world['project'], album.smart_album_id)
        )
    )
    assert again.title == PRIVATE_SUMMARY
    assert _titles(world) == [('saved', SECRET)]


def test_a_saved_album_of_a_private_entry_keeps_no_title_when_the_entry_is_deleted(
    world: dict[str, Any],
) -> None:
    src = source(world)
    key, entry_id = entry(world, src, SECRET)
    asyncio.run(make(world, entry_id))
    _resync(world, key, visibility='private')
    asyncio.run(
        run(world, lambda s: library_calendar.delete_events_not_in(s, world['project'], src, []))
    )
    assert _titles(world) == [('saved', PRIVATE_SUMMARY)]
