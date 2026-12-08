"""The idle-unload tick is scheduled every 60 s, only with on-demand loading and a limit above 0."""

from __future__ import annotations

import pytest

from src.clients import model_residency
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.tasks.beat_schedule import build_schedule


TASK = 'op.periodic.model_idle_unload'


def test_it_runs_every_minute_when_models_load_on_demand(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    monkeypatch.delenv('OP_TRITON_IDLE_UNLOAD_S', raising=False)
    assert build_schedule()['model_idle_unload'] == {
        'task': TASK,
        'schedule': 60.0,
        'options': {'expires': 60},
    }


@pytest.mark.parametrize(('on_demand', 'limit'), [('false', '300'), ('true', '0'), ('false', '0')])
def test_it_is_absent_without_on_demand_or_with_a_zero_limit(
    monkeypatch: pytest.MonkeyPatch, on_demand: str, limit: str
) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', on_demand)
    monkeypatch.setenv('OP_TRITON_IDLE_UNLOAD_S', limit)
    assert 'model_idle_unload' not in build_schedule()


def test_it_is_routed_to_the_periodic_queue() -> None:
    assert ROUTES[TASK] == TaskQueues.PERIODIC


def test_the_limit_is_read_as_a_whole_number_of_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_TRITON_IDLE_UNLOAD_S', raising=False)
    assert model_residency.idle_unload_s() == 300
    monkeypatch.setenv('OP_TRITON_IDLE_UNLOAD_S', '90')
    assert model_residency.idle_unload_s() == 90
    monkeypatch.setenv('OP_TRITON_IDLE_UNLOAD_S', '-1')
    with pytest.raises(ValueError, match='OP_TRITON_IDLE_UNLOAD_S'):
        model_residency.idle_unload_s()
