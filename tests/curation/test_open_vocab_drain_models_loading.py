"""The open-vocabulary drain job waits for the models instead of ending on an engine that is not ready."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import EngineUnavailableError
from src.services.curation import open_vocab_ingest
from src.services.models import model_wait
from src.tasks import jobs_c
from tests._fake_args import fake_job_context


LOADING = model_wait.ModelsState(
    7, ({'name': 'pe_image_encoder', 'state': 'LOADING', 'reason': ''},)
)


class Ctx:
    def __init__(self) -> None:
        self.progresses: list[Any] = []

    def cancelled(self) -> bool:
        return False

    async def progress(self, done, total=None, stage=None, counters=None, **_: Any) -> None:
        self.progresses.append((done, stage, dict(counters or {})))

    async def client(self, _name: str) -> Any:
        class Ingest:
            async def service(self) -> object:
                return object()

        return Ingest()


@pytest.fixture(autouse=True)
def _bound(monkeypatch: pytest.MonkeyPatch) -> None:
    async def bound(_ctx: Any) -> Any:
        return nullcontext()

    monkeypatch.setattr(jobs_c, 'bound_project', bound)
    monkeypatch.setattr(model_wait, 'BACKOFF_START_S', 0.0)
    monkeypatch.setattr(model_wait, 'BACKOFF_CAP_S', 0.0)


@pytest.mark.asyncio
async def test_the_drain_waits_while_the_models_load_and_then_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = SimpleNamespace(n=0)

    async def drain(*_a: Any, **_kw: Any) -> dict[str, int]:
        calls.n += 1
        if calls.n <= 2:
            raise EngineUnavailableError('the image engine is not ready; retry later')
        return {'drained': 5, 'segmenter_down': 0}

    async def read(timeout_s: float = 0) -> model_wait.ModelsState:
        return LOADING

    monkeypatch.setattr(open_vocab_ingest, 'drain_pending', drain)
    monkeypatch.setattr(model_wait, 'read_models_state', read)
    ctx = Ctx()
    assert await jobs_c.open_vocab_drain(fake_job_context(ctx)) == {
        'drained': 5,
        'segmenter_down': 0,
    }
    assert calls.n == 3
    assert any(stage == 'waiting_for_models' for _d, stage, _c in ctx.progresses)
