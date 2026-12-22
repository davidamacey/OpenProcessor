"""A refused upload drops the empty ``models`` version its start created (fakes, no database).

The database side (a labelled row survives a refused re-export) is in
``tests/models/test_export_handler.py``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import model_uploads
from src.domain.job_failure import JobFailedError
from tests._fake_args import fake_job_context


class _Session:
    async def run_sync(self, fn: Any) -> Any:
        return fn('sync-session')

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Ctx:
    job_id = 'job-1'
    params = {'served_name': 'car', 'source_file': '/nowhere/car.pt'}

    def session(self) -> _Session:
        return _Session()

    def cancelled(self) -> bool:
        return False

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


def test_a_refusal_deletes_the_unbuilt_version_then_fails_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import export_tasks

    deleted: list[Any] = []
    monkeypatch.setattr(
        model_uploads, 'latest_model_version', lambda _s, _n: SimpleNamespace(id='model-1')
    )
    monkeypatch.setattr(
        model_uploads, 'delete_unbuilt_version', lambda _s, model_id: deleted.append(model_id)
    )

    async def refuse(*_a: Any, **_k: Any) -> Any:
        raise JobFailedError('model_refused', 'no')

    async def no_sweep(_ctx: Any) -> None:
        return None

    monkeypatch.setattr(export_tasks, '_sweep_staged_uploads', no_sweep)
    monkeypatch.setattr(export_tasks, 'build_model', refuse)
    with pytest.raises(JobFailedError):
        asyncio.run(export_tasks.export_model(fake_job_context(_Ctx())))
    assert deleted == ['model-1']
