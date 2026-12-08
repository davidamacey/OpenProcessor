"""The rows of the library world that the chapter 8 routes act on: a calendar entry with its album, the memory
shown today, a processed photo a memory can take, and a memories profile under which the library still makes
the world's memory (so its refresh is a real request).

The calendar album follows an entry whose window holds the world's dated photos; the memory of
``_library_memory_rows.py`` is the month of June 2019 and a profile that asks one photo of a month offers it.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from curation.cross_project_leak._library_memory_rows import _analyser, _processed
from src.db.repos import config as config_repo
from src.db.session import async_session_factory, project_tx
from src.domain.calendar_albums import during_rule
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories.profile import PROFILE_DOCUMENT, PROFILE_KIND


ENTRY_START = "TIMESTAMP '2019-06-01 00:00'"
ENTRY_END = "TIMESTAMP '2019-12-31 00:00'"
"""The entry's window: wide, because the world's capture times are an hour apart per photo key."""


def seed_calendar_album(conn: Any, project: uuid.UUID) -> str:
    """One ICS calendar with one timed entry and the saved album that follows it: the album's wire id."""
    ((account,),) = conn.execute(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
        "VALUES (%s, 'ics_url', 'shelf-calendar', 'active') RETURNING account_key",
        (project,),
    ).fetchall()
    ((source,),) = conn.execute(
        'INSERT INTO calendar_sources (project_id, account_key, external_id, title, enabled, '
        "time_zone) VALUES (%s, %s, %s, 'shelf-calendar', true, 'UTC') RETURNING source_key",
        (project, account, uuid.uuid4().hex),
    ).fetchall()
    ((entry_key, entry_id),) = conn.execute(
        'INSERT INTO calendar_events (project_id, source_key, external_id, summary, start_at, end_at, '
        'time_zone, event_type, status, visibility, updated_at) VALUES (%s, %s, %s, %s, '
        f"{ENTRY_START}, {ENTRY_END}, 'UTC', 'default', 'confirmed', 'default', now()) "
        'RETURNING calendar_event_key, calendar_event_id',
        (project, source, uuid.uuid4().hex, 'shelf-entry'),
    ).fetchall()
    ((album_id,),) = conn.execute(
        'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, revision, state, mode, '
        "calendar_event_key) VALUES (%s, 'shelf-entry', 'calendar_album', %s, 1, 1, 'saved', 'sync', %s) "
        'RETURNING smart_album_id',
        (project, json.dumps(during_rule(str(entry_id))), entry_key),
    ).fetchall()
    return str(album_id)


def seed_surfaced_today(conn: Any, project: uuid.UUID, memory_key: int) -> None:
    """The memory is the one the daily pick showed today (its open is a write the sweep can see)."""
    conn.execute(
        'INSERT INTO memory_surfaced (project_id, surfaced_on, entity_key, slot, reason) '
        "VALUES (%s, (now() AT TIME ZONE 'UTC')::date, %s, 0, 'new')",
        (project, memory_key),
    )


def seed_processed_photo(conn: Any, project: uuid.UUID, photo_key: int) -> None:
    """Mark a photo processed (faces detected and grouped), as the memory's own photos are, so a memory can
    take it."""
    _processed(conn, project, [photo_key], _analyser(conn))


def seed_first_photo_before_june(conn: Any, photo_key: int) -> None:
    """One photo of May 2019: a month is offered as a period only after the first month of the library, so
    June 2019 (the world's memory) is a full month the library still makes."""
    conn.execute(
        "UPDATE photo_state SET taken_local = TIMESTAMP '2019-05-10 12:00' WHERE photo_key = %s",
        (photo_key,),
    )


async def seed_memories_profile(project: uuid.UUID) -> None:
    """The library's memories profile asks one photo of a month, so the month of the world's memory is a
    candidate the library still makes."""
    body = MemoriesProfileBody(period_min_photos_month=1).model_dump(mode='json')
    async with async_session_factory()() as session, project_tx(session, project):
        await config_repo.save_config(
            session,
            project_id=project,
            kind=PROFILE_KIND,
            name=PROFILE_DOCUMENT,
            body=body,
            expected_revision=None,
            by='sweep',
        )
