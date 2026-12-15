"""A recurring rule costs a read nothing: occurrences are stored rows listed by Google, never worked out here.

Google adds an invitation to the primary calendar, so a rule in a stored entry is not always the person's
own. The read of ``GET {L}/calendar/events`` asks the repository for stored rows of the window and for their
count, and nothing else; the CPU time of the call is the same for a plain entry and for a rule that never
fires. The time is CPU time of the test process (``time.process_time``), so a loaded host does not fail it.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos.library_calendar import EntryRow
from src.schemas.curation.library_calendar import CalendarEventsQuery
from src.services.library.calendar import events
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

LIMIT_S = 0.1
PROJECT = uuid.UUID('11111111-2222-4333-8444-555555555555')


def _entry(key: int) -> EntryRow:
    start = dt.datetime(2026, 6, 1 + key, 9, tzinfo=dt.UTC)
    return EntryRow(
        start, key, uuid.uuid4(), f'Entry {key}', start, start + dt.timedelta(hours=1), None, None,
        'UTC', 'default', 'default', 'Family',
    )  # fmt: skip


def test_a_read_asks_the_repository_for_stored_rows_and_their_count_only(
    monkeypatch: Any,
) -> None:
    asked: list[str] = []

    async def page(*args: Any) -> list[EntryRow]:
        asked.append('window_page')
        return [_entry(k) for k in range(3)]

    async def total(*args: Any) -> int:
        asked.append('window_total')
        return 3

    @asynccontextmanager
    async def tx(session: Any, project: uuid.UUID) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(
        events,
        'repo',
        SimpleNamespace(window_page=page, window_total=total, TOTAL_CAP=10_000),
    )
    monkeypatch.setattr(events, 'project_tx', tx)
    query = CalendarEventsQuery.model_validate({'from': '2026-06-01', 'to': '2026-06-30'})
    began = time.process_time()
    shown = asyncio.run(events.list_events(fake_session(), PROJECT, query))
    assert time.process_time() - began < LIMIT_S
    assert asked == ['window_page', 'window_total']
    assert [e.summary for e in shown.events] == ['Entry 0', 'Entry 1', 'Entry 2']
