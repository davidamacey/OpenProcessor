"""The catalogue of memories, the pure and faked parts: every fresh candidate is made (best first, at most
:data:`~src.services.library.memories.builder.MAX_NEW_PER_BUILD` a build), not three a day.

The build against a database (12 trips and 40 events, the twins, a second build) is in
``tests/library/test_memory_catalogue_db.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_writes as writes
from src.domain.memory_selection import Shot
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories import builder, shots
from src.services.library.memories.candidates import BuildContext, Candidate
from src.services.library.memories.eligibility import Eligibility


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.UUID(int=5)
NOW = dt.datetime(2026, 11, 27, 3, 0, tzinfo=dt.UTC)
TODAY = NOW.date()


def trip(i: int, n: int = 20) -> Candidate:
    start = dt.date(2015, 1, 1) + dt.timedelta(days=30 * i)
    return Candidate('trip', f'trip:{i}', start, start + dt.timedelta(days=3), n, entity_key=i)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _fake_reads(monkeypatch: pytest.MonkeyPatch, made: list[Candidate]) -> None:
    """Everything ``_targets`` reads, with ``made`` as the producer's answer and nothing stored."""
    ctx = BuildContext(PROJECT, MemoriesProfileBody(), TODAY, Eligibility((), {}))
    values = SimpleNamespace(language='en', vlm_titles='off', time_zone=None)

    async def eligibility(*_a: Any) -> Eligibility:
        return ctx.eligibility

    async def context(*_a: Any) -> tuple[BuildContext, Any]:
        return ctx, values

    async def analyser(*_a: Any, **_k: Any) -> int:
        return 1

    async def stored(*_a: Any) -> dict[str, writes.StoredMemory]:
        return {}

    async def history(*_a: Any) -> writes.KindHistory:
        return writes.KindHistory(0, None)

    async def nothing(*_a: Any, **_k: Any) -> Any:
        return 0

    async def kept(*_a: Any, **_k: Any) -> list[frozenset[int]]:
        return []

    async def pool(_s: Any, _p: Any, c: Candidate, *_a: Any) -> shots.Pool:
        taken = dt.datetime(2015, 1, 1, tzinfo=dt.UTC)
        base = 1000 * (c.entity_key or 0)
        return shots.Pool(tuple(Shot(base + k, taken, 0.5) for k in range(c.n_eligible)), {})

    monkeypatch.setattr(builder, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(builder, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(builder, 'eligibility', eligibility)
    monkeypatch.setattr(builder, '_context', context)
    monkeypatch.setattr(builder, 'memories_analyser', analyser)
    monkeypatch.setattr(builder, '_stored', stored)
    monkeypatch.setattr(builder, '_pool', pool)
    monkeypatch.setattr(builder.writes, 'kind_history', history)
    # the daily budget's reads, which the catalogue no longer has
    monkeypatch.setattr(builder.writes, 'created_since', nothing, raising=False)
    monkeypatch.setattr(builder.writes, 'kept_photo_sets', kept)


def test_every_fresh_candidate_is_made_best_first_not_one_a_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = [trip(i, n=10 + i) for i in range(12)]

    async def producer(*_a: Any) -> list[Candidate]:
        return made

    _fake_reads(monkeypatch, made)
    t = asyncio.run(builder._targets(PROJECT, 'trip', producer, NOW))
    assert [c.subject for c in t.todo] == [f'trip:{i}' for i in reversed(range(12))]


def test_a_build_stops_at_the_bound_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = [trip(i) for i in range(builder.MAX_NEW_PER_BUILD + 3)]
    targets = SimpleNamespace(todo=fresh, stored={}, counting=[], n_candidates=len(fresh))
    written: list[str] = []

    async def fake_targets(*_a: Any, **_k: Any) -> Any:
        return targets

    async def write(_p: Any, _t: Any, c: Candidate, *_a: Any, **_k: Any) -> bool:
        written.append(c.subject)
        return True

    monkeypatch.setattr(builder, '_targets', fake_targets)
    monkeypatch.setattr(builder, '_write_one', write)
    result = asyncio.run(
        builder.build_kind(PROJECT, 'trip', None, loaded=None, now=NOW, cancelled=lambda: False)  # type: ignore[arg-type]
    )
    assert result.created == len(written) == builder.MAX_NEW_PER_BUILD
    assert result.bounded is True
    small = SimpleNamespace(todo=fresh[:5], stored={}, counting=[], n_candidates=5)
    monkeypatch.setattr(builder, '_targets', lambda *_a, **_k: asyncio.sleep(0, small))
    again = asyncio.run(
        builder.build_kind(PROJECT, 'trip', None, loaded=None, now=NOW, cancelled=lambda: False)  # type: ignore[arg-type]
    )
    assert (again.created, again.bounded) == (5, False)
