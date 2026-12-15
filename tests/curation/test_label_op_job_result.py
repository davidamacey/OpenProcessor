"""The result of the ``label_op`` job: ``{op_id, updated, conflicts, complete}``
(docs/design/curation_api_contract.md, ``PUT /crops/batch_label``)."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.curation.label_ops import record as ops
from tests._fake_args import fake_job_context


class _Ctx:
    params = {'op_id': 'op-1', 'spec': {'kind': 'label'}, 'total': 5}
    resume_from = None
    job_id = 'job-1'

    def cancelled(self) -> bool:
        return False

    def session(self) -> Any:
        return contextlib.nullcontext(object())

    async def checkpoint(self, _cursor: dict[str, Any]) -> None:
        return None

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Five ids, two of them not written (deleted or locked while the job ran)."""
    ids = [f'c{i}' for i in range(5)]
    saved = SimpleNamespace(record=SimpleNamespace(status='writing', count=0, finished_at=None))

    async def read_op(_op_id: str) -> Any:
        return saved.record

    async def save_op(_record: Any) -> None:
        return None

    async def read_items(_s: Any, _job: Any, *, start: int, limit: int) -> list[str]:
        return ids[start : start + limit]

    async def write_page(_project: Any, _op: Any, _build: Any, page: list[str]) -> Any:
        return SimpleNamespace(written=[i for i in page if i not in ('c1', 'c3')])

    monkeypatch.setattr(ops, 'read_op', read_op)
    monkeypatch.setattr(ops, 'save_op', save_op)
    monkeypatch.setattr(ops.job_items, 'read_items', read_items)
    monkeypatch.setattr(ops, 'write_page', write_page)
    monkeypatch.setattr(ops, 'current_project_id', lambda: 'project')
    return saved


def test_the_job_result_counts_the_crops_it_did_not_write(patched: SimpleNamespace) -> None:
    result = asyncio.run(ops.run_relabel(fake_job_context(_Ctx())))
    assert result == {'op_id': 'op-1', 'updated': 3, 'conflicts': 2, 'complete': True}
    assert patched.record.count == 3
