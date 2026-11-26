"""An event the events job made or changed is queued for group-mode judging, without a database.

Group-mode meanings are judged from an event's mean vector, and only when the meanings build is handed one
of the event's photos. Photos matched before their event existed are never handed again, so the events
job opens a ledger row (kind ``event_meanings``) on a member photo of every event whose membership it
changes. The rows on a real PostgreSQL are in ``test_events_incremental.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import event_judge_work
from src.services.library import events


PROJECT = uuid.uuid4()
ANALYSER = 7


class _Session:
    """Records the statements a unit of work sends (the repository calls that matter are patched)."""

    def __init__(self, log: list[tuple[str, dict[str, Any]]]) -> None:
        self.log = log

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self.log.append((str(statement), params or {}))
        return SimpleNamespace(rowcount=len((params or {}).get('keys', ())))

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    statements: list[tuple[str, dict[str, Any]]] = []

    @contextlib.asynccontextmanager
    async def project_tx(session: Any, _project: uuid.UUID) -> Any:
        yield session

    async def lock_photos(_session: Any, keys: Any) -> list[int]:
        return sorted(set(keys))

    async def nothing(*_a: Any, **_k: Any) -> int:
        return 0

    monkeypatch.setattr(events, 'async_session_factory', lambda: lambda: _Session(statements))
    monkeypatch.setattr(events, 'project_tx', project_tx)
    monkeypatch.setattr(events, 'lock_photos', lock_photos)
    monkeypatch.setattr(events, 'lock_entities', nothing)
    monkeypatch.setattr(events, 'upsert_results', nothing)
    monkeypatch.setattr(events, 'store_memberships', nothing)
    monkeypatch.setattr(events.repo, 'delete_edges', nothing)
    return statements


def _opened(log: list[tuple[str, dict[str, Any]]]) -> list[int]:
    return sorted(
        key
        for statement, params in log
        if 'analysis_ledger' in statement and params.get('kind') == event_judge_work.KIND
        for key in params['keys']
    )


def _write(wanted: dict[int, set[int]], before: dict[int, set[int]]) -> int:
    return asyncio.run(events._write_edges(PROJECT, ANALYSER, wanted, before))


def test_a_new_event_opens_a_judging_row_on_one_of_its_photos(
    log: list[tuple[str, dict[str, Any]]],
) -> None:
    _write({1: {10, 11, 12}}, {})
    assert _opened(log) == [10]


def test_an_event_that_gained_a_photo_is_queued_and_one_that_did_not_change_is_not(
    log: list[tuple[str, dict[str, Any]]],
) -> None:
    _write(
        {1: {10, 11, 12}, 2: {20, 21}},
        {1: {10, 11}, 2: {20, 21}},
    )
    assert _opened(log) == [10]


def test_an_event_that_lost_a_photo_is_queued_on_a_photo_it_still_holds(
    log: list[tuple[str, dict[str, Any]]],
) -> None:
    _write({1: {11, 12}}, {1: {10, 11, 12}})
    assert _opened(log) == [11]


def test_an_event_that_is_deleted_is_not_queued(log: list[tuple[str, dict[str, Any]]]) -> None:
    _write({}, {1: {10, 11}})
    assert _opened(log) == []
