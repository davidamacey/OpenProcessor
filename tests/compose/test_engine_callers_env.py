"""Every Python process that calls the frame engine finds it and names the families it serves natively.

``src/clients/model_server.py`` routes a model to the engine only when its family is in
``OP_FRAME_ENGINE_NATIVE_FAMILIES`` (nothing is read while the variable is unset), and
``src/config/frame_engine.py`` reads the address from ``OP_FRAME_ENGINE_URL``. The trainer and the export
worker promote models through the engine, so they carry both beside the API and the workers.
Docs: https://docs.docker.com/reference/compose-file/services/#environment.
"""

from __future__ import annotations

import pytest

from compose._helpers import render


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
FAMILIES = 'yolo,pe,clip,plate,faces,ocr'


@pytest.mark.parametrize('service', ENGINE_CALLERS)
def test_a_caller_carries_the_engine_address_and_the_native_families(service: str) -> None:
    env = render({})[service]['environment']
    assert env['OP_FRAME_ENGINE_URL'] == 'frame-engine:8001'
    assert env['OP_FRAME_ENGINE_NATIVE_FAMILIES'] == FAMILIES


def test_one_setting_names_the_families_for_the_engine_and_every_caller() -> None:
    services = render({'OP_FRAME_ENGINE_NATIVE_FAMILIES': 'yolo,pe'})
    for name in ('frame-engine', *ENGINE_CALLERS):
        assert services[name]['environment']['OP_FRAME_ENGINE_NATIVE_FAMILIES'] == 'yolo,pe', name


def test_no_service_carries_a_retired_triton_setting() -> None:
    carrying = {
        f'{name}: {key}'
        for name, spec in render({}).items()
        for key in spec.get('environment') or {}
        if key.startswith('OP_TRITON_')
    }
    assert carrying == set()
