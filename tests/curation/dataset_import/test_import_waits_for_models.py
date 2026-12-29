"""A dataset import that meets models still loading waits and imports the chunk again.

Before, the chunk failed, and enough consecutive failed chunks failed the job. The ledger rows of a
chunk that did not run stay pending, so "again" is what a resumed run does.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.clients.engine_control import EngineControlError
from src.core.exceptions import EngineUnavailableError
from src.services.curation.dataset_import import runner
from src.services.curation.dataset_import.report import ImportReport
from src.services.models import model_wait


class Ledger:
    def __init__(self, n: int) -> None:
        self.pending = [SimpleNamespace(key=f'k{i}', prior=None, order=i) for i in range(n)]
        self.finished = 0

    async def seed(self, _entries: Any) -> None:
        return None

    async def finished_report(self) -> tuple[ImportReport, int]:
        return ImportReport(), 0

    async def claim(self, limit: int, *, after: int) -> list[Any]:
        return [c for c in self.pending if c.order > after][:limit]

    async def save_report(self, _report: Any, *, issues: list[dict[str, Any]]) -> None:
        self.issues = issues


class Job:
    def __init__(self) -> None:
        self.stages: list[str | None] = []

    def cancelled(self) -> bool:
        return False

    async def progress(self, done, total=None, stage=None, counters=None, **_: Any) -> None:
        self.stages.append(stage)


def _ctx(n: int) -> Any:
    return SimpleNamespace(ledger=Ledger(n), uses_detector=False, profile=None, after_chunk=None)


def _entries(n: int) -> list[Any]:
    return [SimpleNamespace(rel_path=f'k{i}') for i in range(n)]


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_DATASET_IMPORT_CHUNK', '4')
    monkeypatch.setattr(model_wait, 'BACKOFF_START_S', 0.0)
    monkeypatch.setattr(model_wait, 'BACKOFF_CAP_S', 0.0)


def _models(monkeypatch: pytest.MonkeyPatch, *states: model_wait.ModelsState) -> None:
    asked = list(states)

    async def read(timeout_s: float = 0) -> model_wait.ModelsState:
        return asked.pop(0) if len(asked) > 1 else asked[0]

    monkeypatch.setattr(model_wait, 'read_models_state', read)


LOADING = model_wait.ModelsState(
    7, ({'name': 'pe_image_encoder', 'state': 'LOADING', 'reason': ''},)
)


@pytest.mark.asyncio
async def test_a_chunk_met_while_the_models_load_is_imported_again_and_no_chunk_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    async def import_chunk(_ctx: Any, entries: list[Any], _prior: Any, **_: Any) -> ImportReport:
        calls.append(len(entries))
        if len(calls) <= 2:
            raise EngineUnavailableError('the image engine is not ready; retry later')
        return ImportReport(images_created=len(entries))

    monkeypatch.setattr(runner, 'import_chunk', import_chunk)
    _models(monkeypatch, LOADING, LOADING, model_wait.ModelsState(7))
    job = Job()
    outcome = await runner.run_import_job(job, _ctx(8), _entries(8))
    assert calls == [4, 4, 4, 4]  # chunk 1 three times, chunk 2 once
    assert outcome.failed_chunks == []
    assert outcome.error is None
    assert outcome.report.images_created == 8
    assert job.stages.count(model_wait.WAIT_STAGE) == 2


@pytest.mark.asyncio
async def test_a_missing_model_ends_the_import_at_once_with_its_stable_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def import_chunk(*_a: Any, **_: Any) -> ImportReport:
        raise EngineUnavailableError('the image engine is not ready; retry later')

    monkeypatch.setattr(runner, 'import_chunk', import_chunk)
    gone = model_wait.ModelsState(
        7, ({'name': 'yolo', 'state': 'MISSING', 'reason': 'not in the model repository'},)
    )
    _models(monkeypatch, gone)
    outcome = await runner.run_import_job(Job(), _ctx(8), _entries(8))
    assert outcome.error_code == 'model_unavailable'
    assert 'yolo (MISSING): not in the model repository' in (outcome.error or '')


@pytest.mark.asyncio
async def test_a_chunk_with_a_real_error_still_fails_as_a_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def import_chunk(*_a: Any, **_: Any) -> ImportReport:
        nonlocal calls
        calls += 1
        raise RuntimeError('boom')

    monkeypatch.setattr(runner, 'import_chunk', import_chunk)
    _models(monkeypatch, model_wait.ModelsState(7))
    outcome = await runner.run_import_job(Job(), _ctx(8), _entries(8))
    assert outcome.failed_chunks == [0, 1]
    assert calls == 2


@pytest.mark.asyncio
async def test_a_refused_sign_in_ends_the_import_at_once_and_fails_no_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def import_chunk(*_a: Any, **_: Any) -> ImportReport:
        nonlocal calls
        calls += 1
        raise EngineControlError('engine load pe: refused', status='StatusCode.UNAUTHENTICATED')

    monkeypatch.setattr(runner, 'import_chunk', import_chunk)
    _models(monkeypatch, model_wait.ModelsState(7))
    outcome = await runner.run_import_job(Job(), _ctx(8), _entries(8))
    assert calls == 1
    assert outcome.error_code == 'engine_credentials_refused'
    assert outcome.failed_chunks == []
