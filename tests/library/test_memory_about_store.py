"""The ``about`` rows of a stored memory are made exactly the memory's subjects through the one relation writer,
from the stored rows read in one statement, never touching a subject that is gone (stand-in reads)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import graph_relations, graph_trigger_reads
from src.domain.graph_model import StageResult
from src.services.library.memories import store
from src.services.library.memories.about import Subject
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

MEMORY, ANA, BO, GONE = 500, 11, 12, 13
DAY = dt.date(2026, 12, 5)


def _write(monkeypatch: pytest.MonkeyPatch, subjects: tuple[Subject, ...]) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def stored(_s: Any, _p: Any, keys: Any) -> list[graph_trigger_reads.About]:
        seen['asked'] = list(keys)
        return [
            graph_trigger_reads.About(MEMORY, BO, 1.0),
            graph_trigger_reads.About(MEMORY, 99, 1.0),
        ]

    async def lock(_s: Any, keys: Any) -> list[int]:
        seen['locked'] = list(keys)
        return [k for k in keys if k != GONE]

    async def diff(
        _s: Any, _p: Any, relation: str, analyser: int, built_on: dt.date, wanted: Any, stored: Any
    ) -> StageResult:
        seen['diff'] = (relation, analyser, built_on, list(wanted), list(stored))
        return StageResult(0, 0, 0)

    monkeypatch.setattr(graph_trigger_reads, 'about_of_memories', stored)
    monkeypatch.setattr(store, 'lock_entities', lock)
    monkeypatch.setattr(graph_relations, 'write_diff', diff)
    asyncio.run(
        store.write_about(fake_session(SimpleNamespace()), uuid.uuid4(), MEMORY, 3, DAY, subjects)
    )
    return seen


def test_the_subjects_are_the_wanted_rows_and_the_stored_ones_the_range_of_the_diff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _write(monkeypatch, (Subject(ANA, 0.5), Subject(BO, 1.0)))
    relation, analyser, built_on, wanted, stored = seen['diff']
    assert (relation, analyser, built_on) == ('about', 3, DAY)
    assert [(w.src_key, w.dst_key, w.weight, w.relation) for w in wanted] == [
        (MEMORY, ANA, 0.5, 'about'),
        (MEMORY, BO, 1.0, 'about'),
    ]
    assert stored == [(MEMORY, BO), (MEMORY, 99)], 'the stale subject 99 goes in the diff'
    assert seen['asked'] == [MEMORY]


def test_a_subject_erased_meanwhile_is_left_out_not_a_failed_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _write(monkeypatch, (Subject(ANA, 0.5), Subject(GONE, 1.0)))
    assert [w.dst_key for w in seen['diff'][3]] == [ANA]
    assert seen['locked'] == [ANA, GONE]


def test_a_memory_with_no_subject_loses_its_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _write(monkeypatch, ())
    assert seen['diff'][3] == []
    assert seen['diff'][4] == [(MEMORY, BO), (MEMORY, 99)]
