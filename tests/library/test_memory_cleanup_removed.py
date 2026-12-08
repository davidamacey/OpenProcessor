"""The clean-up says why each memory it deleted went: the reason the build retired it with, or the age rule's."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_writes as writes
from src.domain.memory_catalogue import NOT_MADE_ANY_MORE, TOO_FEW_MOMENTS
from src.services.library.memories import cleanup


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.UUID(int=5)
NOW = dt.datetime(2026, 12, 5, 3, tzinfo=dt.UTC)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _fake_clean_up(monkeypatch: pytest.MonkeyPatch, gone: list[writes.GoneMemory]) -> None:
    async def terms(*_a: Any) -> Any:
        return SimpleNamespace()

    async def lock(*_a: Any) -> list[int]:
        return [g.entity_key for g in gone]

    async def delete(*_a: Any) -> list[writes.GoneMemory]:
        return gone

    monkeypatch.setattr(cleanup, '_terms', terms)
    monkeypatch.setattr(cleanup, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(cleanup, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(cleanup.writes, 'lock_cleanable', lock)
    monkeypatch.setattr(cleanup.writes, 'delete_cleanable', delete)


def test_each_removed_memory_carries_its_public_id_kind_and_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retired = writes.GoneMemory(1, uuid.UUID(int=101), 'event')
    aged = writes.GoneMemory(2, uuid.UUID(int=102), 'on_this_day')
    _fake_clean_up(monkeypatch, [retired, aged])
    done = asyncio.run(
        cleanup.clean_memories(
            PROJECT, ['event', 'on_this_day'], [], retired={1: TOO_FEW_MOMENTS}, now=NOW
        )
    )
    assert done.counts == {'event': 1, 'on_this_day': 1}
    assert done.removed == [
        cleanup.Removed(uuid.UUID(int=101), 'event', TOO_FEW_MOMENTS),
        cleanup.Removed(uuid.UUID(int=102), 'on_this_day', NOT_MADE_ANY_MORE),
    ]


def test_nothing_deleted_is_nothing_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_clean_up(monkeypatch, [])
    done = asyncio.run(cleanup.clean_memories(PROJECT, ['event'], [], now=NOW))
    assert (done.counts, done.removed) == ({}, [])
    assert asyncio.run(cleanup.clean_memories(PROJECT, [], [], now=NOW)) == cleanup.Cleaned({}, [])
