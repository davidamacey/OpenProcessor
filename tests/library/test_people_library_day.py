"""A person's age and the "not in the future" check read the library's own day, not the UTC date."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.library_people_reads import PersonRow
from src.db.repos.person_details import BirthDateRow
from src.schemas.curation.library_people import PersonPatch
from src.schemas.curation.library_today import BirthDate
from src.services.library import settings
from src.services.library.people import edits, listing


NOW = dt.datetime(2026, 12, 31, 20, 0, tzinfo=dt.UTC)
"""31 December in UTC, already 1 January 2027 in Auckland."""


def _library_in(monkeypatch: pytest.MonkeyPatch, zone: str) -> None:
    async def read_values(session: Any, project: Any) -> Any:
        return settings.LibraryValues(time_zone=zone)

    monkeypatch.setattr(
        settings,
        'dt',
        SimpleNamespace(datetime=SimpleNamespace(now=lambda _tz=None: NOW), UTC=dt.UTC),
    )
    monkeypatch.setattr(settings, 'read_values', read_values)


def test_an_age_turns_on_the_libraries_new_year(monkeypatch: pytest.MonkeyPatch) -> None:
    _library_in(monkeypatch, 'Pacific/Auckland')
    birth = BirthDateRow(1, 1, 2000)

    async def read_birth_dates(session: Any, keys: Any) -> Any:
        return {1: birth}

    async def no_counts(*a: Any, **k: Any) -> Any:
        return {}

    async def viewed(session: Any, project: Any, view: Any, rows: Any) -> Any:
        return [
            PersonRow(
                entity_key=1,
                person_id=uuid.uuid4(),
                name='A',
                hidden=False,
                photo_count=0,
                revision=1,
                state='named',
                cover_face_id=None,
                cover_key=None,
            )
        ]

    monkeypatch.setattr(listing, 'read_birth_dates', read_birth_dates)
    monkeypatch.setattr(listing.reads, 'face_counts', no_counts)
    monkeypatch.setattr(listing, 'viewed_rows', viewed)
    monkeypatch.setattr(listing, '_state', lambda row: 'named')

    async def no_relations(*a: Any) -> Any:
        return [], []

    monkeypatch.setattr(listing.relations, 'relations_of', no_relations)
    row: Any = SimpleNamespace(entity_key=1, revision=1)
    view: Any = SimpleNamespace(where='', params={})
    page = asyncio.run(listing.read_person(cast('Any', None), uuid.uuid4(), row, view))
    assert page.age_years == 27


def test_a_birth_date_is_in_the_future_by_the_libraries_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _library_in(monkeypatch, 'Pacific/Auckland')

    class Session:
        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *a: Any) -> None:
            return None

    class Tx:
        def __init__(self, *a: Any) -> None: ...

        async def __aenter__(self) -> None: ...

        async def __aexit__(self, *a: Any) -> None:
            return None

    async def held(session: Any, keys: Any) -> Any:
        return {}

    monkeypatch.setattr(edits, 'async_session_factory', lambda: lambda: Session())
    monkeypatch.setattr(edits, 'project_tx', Tx)
    monkeypatch.setattr(edits, 'read_birth_dates', held)
    person = SimpleNamespace(name='Ana', entity_key=1)
    # 2 Jan 2027 is tomorrow in Auckland on this instant; 1 Jan 2027 is today there and was tomorrow in UTC.
    ok = PersonPatch(expected_revision=1, birth_date=BirthDate(month=1, day=1, year=2027))
    assert (
        asyncio.run(edits._birth_change(uuid.uuid4(), cast('PersonRow', person), None, ok))
        is not None
    )
    future = PersonPatch(expected_revision=1, birth_date=BirthDate(month=1, day=2, year=2027))
    with pytest.raises(RequestRejectedError):
        asyncio.run(edits._birth_change(uuid.uuid4(), cast('PersonRow', person), None, future))
