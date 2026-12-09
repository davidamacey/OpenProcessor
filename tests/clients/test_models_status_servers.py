"""The models status route reads each model's state and counters from the frame engine
(``server_status.py``)."""

from __future__ import annotations

from typing import Any

import pytest
from clients._engine_server import YOLO, Running

from src.services.models import server_status


@pytest.mark.asyncio
async def test_a_model_reads_its_state_and_counters_from_the_engine(engine: Running) -> None:
    engine.engine.states[YOLO] = 'READY'

    probe = await server_status.probe_engine()

    assert probe.reachable
    assert probe.states[YOLO]['state'] == 'READY'
    assert probe.metrics[YOLO]['inference_count'] == 7
    assert probe.metrics[YOLO]['exec_count'] == 3
    assert probe.metrics[YOLO]['compute_infer_us'] == 2500.0  # 2.5 ms of compute
    assert probe.endpoint == engine.url


@pytest.mark.asyncio
async def test_an_engine_that_cannot_answer_is_not_reachable(engine: Running) -> None:
    engine.stop()

    probe = await server_status.probe_engine()

    assert not probe.reachable
    assert probe.states == {}


def test_the_engine_statistics_are_read_under_the_status_page_names() -> None:
    stats: dict[str, Any] = {
        'model_stats': [
            {
                'name': 'm',
                'inference_count': '12',
                'execution_count': '4',
                'inference_stats': {
                    'compute_infer': {'count': '4', 'ns': '3000000'},
                    'fail': {'count': '2'},
                },
            },
            {'name': 'unused'},
        ]
    }
    assert server_status.engine_metrics(stats)['m'] == {
        'inference_count': 12.0,
        'exec_count': 4.0,
        'compute_infer_us': 3000.0,
        'inference_failed': 2.0,
    }
    assert server_status.engine_metrics(stats)['unused']['inference_count'] == 0.0
