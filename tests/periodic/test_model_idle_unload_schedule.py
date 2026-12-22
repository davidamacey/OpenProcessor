"""The idle-unload tick is scheduled every 60 s, only with a limit above 0."""

from __future__ import annotations

import pytest

from src.clients import model_residency
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.tasks.beat_schedule import build_schedule
from tests._server_settings_fake import serve_models_off


TASK = 'op.periodic.model_idle_unload'


def test_it_runs_every_minute_when_models_load_on_demand(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '300')
    assert build_schedule()['model_idle_unload'] == {
        'task': TASK,
        'schedule': 60.0,
        'options': {'expires': 60},
    }


def test_it_is_absent_with_a_zero_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '0')
    assert 'model_idle_unload' not in build_schedule()


def test_it_is_routed_to_the_periodic_queue() -> None:
    assert ROUTES[TASK] == TaskQueues.PERIODIC


def test_the_limit_is_read_as_a_whole_number_of_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_MODEL_IDLE_UNLOAD_S', raising=False)
    assert model_residency.idle_unload_s() == 0
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '90')
    assert model_residency.idle_unload_s() == 90
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '-1')
    with pytest.raises(ValueError, match='OP_MODEL_IDLE_UNLOAD_S'):
        model_residency.idle_unload_s()


@pytest.mark.asyncio
async def test_a_model_turned_off_is_not_put_back_after_a_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.periodic import model_idle_unload

    seen: list[frozenset[str]] = []

    async def serve(_frame_engine: object, *, preloaded: frozenset[str]) -> dict[str, list[str]]:
        seen.append(preloaded)
        return {}

    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '0')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a_model,b_model')
    monkeypatch.setattr(model_idle_unload, 'sequencer_enabled', lambda: True)
    monkeypatch.setattr(model_idle_unload.home_sequencer, 'serve', serve)
    serve_models_off(monkeypatch, 'b_model')

    await model_idle_unload.tick()

    assert seen == [frozenset({'a_model'})]
