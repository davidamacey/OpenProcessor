"""The result writers count what the record did not take and write per chunk, not per item.

A score or a projection point names its item by the wire id; the key read and the upsert run once per
chunk of at most 1,000 ids (``item_keys_by_crop_id`` and ``upsert_results``, stubbed here: the
statements are held by the db tests).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _scan import parsed, spelling

from src.services.curation import embedding_viz
from src.services.curation.item_scores import job as scores_job


PROJECT = uuid.UUID(int=7)


class _Record:
    """Stands in for the repos: ``gone`` ids have no item; every write is kept."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, gone: frozenset[str] = frozenset()):
        self.key_reads: list[list[str]] = []
        self.writes: list[list[Any]] = []
        self.analysers: list[dict[str, Any]] = []

        async def keys(_session: Any, _project: Any, ids: Any) -> dict[str, int]:
            ids = list(ids)
            self.key_reads.append(ids)
            return {i: n for n, i in enumerate(ids) if i not in gone}

        async def upsert(_session: Any, _project: Any, writes: Any) -> int:
            self.writes.append(list(writes))
            return sum(len(w.rows) for w in writes)

        async def analyser(_session: Any, **kw: Any) -> int:
            self.analysers.append(kw)
            return 11

        monkeypatch.setattr('src.db.repos.items.item_keys_by_crop_id', keys)
        monkeypatch.setattr('src.db.repos.results.upsert_results', upsert)
        monkeypatch.setattr('src.db.repos.analysers.get_or_create_analyser', analyser)

    @asynccontextmanager
    async def session(self):
        yield object()


def _result(n: int) -> Any:
    return SimpleNamespace(
        scorer='uniqueness',
        version='v1',
        scored_at=datetime.now(UTC).isoformat(),
        scores={f'c{i}': float(i) for i in range(n)},
    )


@pytest.mark.asyncio
async def test_a_score_write_reports_the_items_that_are_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record(monkeypatch, gone=frozenset({'c1', 'c2', 'c3'}))

    assert await scores_job.write_scores(record.session, PROJECT, _result(4)) == 3
    (write,) = record.writes[0]
    assert [r['item_key'] for r in write.rows] == [0]


@pytest.mark.asyncio
async def test_a_score_write_keeps_the_analyser_and_the_kind_on_every_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record(monkeypatch)

    assert await scores_job.write_scores(record.session, PROJECT, _result(3)) == 0
    assert record.analysers == [
        {'kind': 'score', 'name': 'uniqueness', 'version': 'v1', 'params': {}}
    ]
    (write,) = record.writes[0]
    assert write.table == 'item_scores'
    assert {(r['analyser_id'], r['kind']) for r in write.rows} == {(11, 'uniqueness')}


@pytest.mark.asyncio
async def test_2500_scores_make_three_key_reads_and_three_upserts_not_2500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record(monkeypatch)

    await scores_job.write_scores(record.session, PROJECT, _result(2_500))

    assert [len(ids) for ids in record.key_reads] == [1_000, 1_000, 500]
    assert [len(w[0].rows) for w in record.writes] == [1_000, 1_000, 500]


@pytest.mark.asyncio
async def test_viz_write_counts_only_the_items_that_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _Record(monkeypatch, gone=frozenset({'c0', 'c1'}))
    ids = [f'c{i}' for i in range(5)]

    written = await embedding_viz._write_coordinates(
        record.session, PROJECT, ids, np.zeros((5, 2), dtype=np.float32)
    )

    assert written == 3
    assert record.analysers[0]['kind'] == 'projection'


@pytest.mark.asyncio
async def test_viz_write_fails_when_nothing_was_written(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _Record(monkeypatch, gone=frozenset({'c0', 'c1'}))

    with pytest.raises(RuntimeError, match='no viz coordinate'):
        await embedding_viz._write_coordinates(
            record.session, PROJECT, ['c0', 'c1'], np.zeros((2, 2), dtype=np.float32)
        )


@pytest.mark.asyncio
async def test_a_projection_write_is_one_upsert_per_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _Record(monkeypatch)
    ids = [f'c{i}' for i in range(2_100)]

    assert (
        await embedding_viz._write_coordinates(
            record.session, PROJECT, ids, np.zeros((2_100, 2), dtype=np.float32)
        )
        == 2_100
    )
    assert [len(w[0].rows) for w in record.writes] == [1_000, 1_000, 100]
    assert {w[0].table for w in record.writes} == {'item_projections'}


def test_no_curation_service_discards_a_bulk_response() -> None:
    """An awaited ``.bulk(...)`` used as a bare statement drops the per-item errors."""
    import ast

    offenders: list[str] = []
    for path in spelling('bulk', 'src/services/curation'):  # the call spells its attribute
        for node in ast.walk(parsed(path)):
            if not isinstance(node, ast.Expr):
                continue
            call: ast.expr | None = node.value
            call = call.value if isinstance(call, ast.Await) else None
            func = getattr(call, 'func', None)
            if isinstance(func, ast.Attribute) and func.attr == 'bulk':
                offenders.append(f'{path}:{node.lineno}')
    assert not offenders, offenders
