"""Every Python process that calls the frame engine finds it, and no service carries a retired setting.

``src/config/frame_engine.py`` reads the address from ``OP_FRAME_ENGINE_URL``. The trainer and the
export worker promote models through the engine, so they carry it beside the API and the workers.
Every model runs in the engine, so no process names model families any more: a retired name in a
service's environment would make the Python processes refuse to start (``reject_retired_env``).
Docs: https://docs.docker.com/reference/compose-file/services/#environment.
"""

from __future__ import annotations

import pytest

from compose._helpers import render
from src.config.retired_env import RETIRED_ENV


ENGINE_CALLERS = (
    'api-py',
    'jobs-worker',
    'periodic-worker',
    'open-vocab-worker',
    'media-analyse-worker',
    'curation-detection-worker',
    'curation-auto-label-worker',
    'curation-trainer',
    'model-export-worker',
    'curation-evaluator',
)


@pytest.mark.parametrize('service', ENGINE_CALLERS)
def test_a_caller_carries_the_engine_address(service: str) -> None:
    env = render({})[service]['environment']
    assert env['OP_FRAME_ENGINE_URL'] == 'frame-engine:8001'


def test_no_service_carries_a_retired_setting() -> None:
    carrying = {
        f'{name}: {key}'
        for name, spec in render({}).items()
        for key in spec.get('environment') or {}
        if key.startswith('OP_TRITON_') or key in RETIRED_ENV
    }
    assert carrying == set()
