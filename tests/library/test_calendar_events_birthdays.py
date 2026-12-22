"""``GET {L}/calendar/events`` for the birthday screen: it can ask for birthday entries only, and each row says
which person the entry is linked to (the live end of the person's merge chain)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from src.db.repos import library_calendar as repo, library_people_reads
from src.schemas.curation.library_calendar import CalendarEventsQuery
from src.services.library.calendar import events


PERSON = uuid.UUID('7d2f9a10-5b3c-4e6a-8c1d-0a9b8c7d6e5f')


def _query(**extra: Any) -> CalendarEventsQuery:
    return CalendarEventsQuery.model_validate({'from': '2026-06-01', 'to': '2026-06-30', **extra})


def _entry(key: int, person_key: int | None) -> repo.EntryRow:
    return repo.EntryRow(
        dt.datetime(2026, 6, 13, tzinfo=dt.UTC), key, uuid.UUID(int=key), 'Anna', None, None,
        dt.date(2026, 6, 13), dt.date(2026, 6, 14), 'UTC', 'birthday', 'default', 'Family', person_key,
    )  # fmt: skip


def test_only_birthdays_can_be_asked_for() -> None:
    assert _query(event_type='birthday').event_type == 'birthday'
    assert _query().event_type is None
    with pytest.raises(ValidationError):
        _query(event_type='meeting')


def test_the_window_statement_narrows_to_the_entry_type() -> None:
    day = dt.date(2026, 6, 1)
    at = dt.datetime(2026, 6, 1, tzinfo=dt.UTC)
    narrowed = repo.window_statement(uuid.uuid4(), at, at, day, day, None, 10, 'birthday')
    every = repo.window_statement(uuid.uuid4(), at, at, day, day, None, 10)
    assert 'event_type = ' in str(narrowed.compile(dialect=postgresql.dialect()))
    assert 'event_type = ' not in str(every.compile(dialect=postgresql.dialect()))


def test_each_row_names_the_linked_person(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    async def page(*args: Any) -> list[repo.EntryRow]:
        asked.append(args[-1])
        return [_entry(1, 41), _entry(2, None), _entry(3, 99)]

    async def total(*args: Any) -> int:
        asked.append(args[-1])
        return 3

    async def persons(session: Any, project: Any, keys: Any) -> dict[int, Any]:
        assert sorted(keys) == [41, 99]
        return {41: SimpleNamespace(person_id=PERSON, name='Ana')}  # 99: a person who is gone

    @contextlib.asynccontextmanager
    async def tx(*_: Any):
        yield

    monkeypatch.setattr(events, 'project_tx', tx)
    monkeypatch.setattr(repo, 'window_page', page)
    monkeypatch.setattr(repo, 'window_total', total)
    monkeypatch.setattr(library_people_reads, 'persons_of_keys', persons, raising=False)

    session: Any = None  # the patched reads never touch it
    got = asyncio.run(events.list_events(session, uuid.uuid4(), _query(event_type='birthday')))

    assert asked == ['birthday', 'birthday']
    assert [(r.person_id, r.person_name) for r in got.events] == [
        (str(PERSON), 'Ana'),
        (None, None),
        (None, None),
    ]
