"""The list of models the engine loads at start reaches every service that judges model readiness.

``OP_MODEL_PRELOAD`` is derived by the installer, the CLI and the Makefile in their shell
(``scripts/lib/compose_files.sh``, ``compose_model_preload``) and is not written to ``.env``, so a
service that reads ``.env`` through ``env_file`` never sees it. Compose interpolation fills
``${OP_MODEL_PRELOAD:-}`` from the shell or the project ``.env``
(https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/): the frame
engine and every reader get one value from one place. A service that lacked it read "no list", held
every required model to READY while the engine loaded only the text tower, and answered 503 on
``/ready`` for good (``src/services/models/model_readiness.py``, ``on_demand_model_names``).
"""

from __future__ import annotations

from typing import Any

import pytest

from compose._helpers import _load_yaml, _services, default_model_preload, overlay, render
from src.clients import model_residency
from src.config.settings import ServedModels


PASS_THROUGH = 'OP_MODEL_PRELOAD=${OP_MODEL_PRELOAD:-}'
#: Services that name the encoder or the engine and are not judged by the readiness rules: the
#: migration only reads the encoder, the build and evaluation stacks name the models they run, and the
#: engine takes the same list under its own name (the test of the shell's value below).
NOT_READERS = frozenset(
    {
        'db-migrate',
        'frame-engine',
        'model-export-worker',
        'curation-evaluator',
        'curation-trainer',
    }
)
#: The home overlay's combined app runs the API and every worker in one container.
HOME = overlay('home')


def _entries(service: dict[str, Any]) -> list[str]:
    env = service.get('environment') or []
    if isinstance(env, dict):
        return [f'{k}={v}' for k, v in env.items()]
    return [str(e) for e in env]


def _readers() -> list[str]:
    """The services that call the engine (``OP_FRAME_ENGINE_URL``) or read the encoder rule
    (``OP_CORE_ENCODER``), which the readiness rules read beside the preload list."""
    found = []
    for name, service in _services().items():
        keys = {e.split('=', 1)[0] for e in _entries(service)}
        if keys & {'OP_FRAME_ENGINE_URL', 'OP_CORE_ENCODER'} and name not in NOT_READERS:
            found.append(name)
    return found


def test_the_readers_are_found() -> None:
    assert {'api-py', 'jobs-worker', 'periodic-worker', 'curation-detection-worker'} <= set(
        _readers()
    )


@pytest.mark.parametrize('service', _readers())
def test_the_service_passes_the_preload_list_through_interpolation(service: str) -> None:
    assert PASS_THROUGH in _entries(_services()[service])


def test_the_home_app_passes_the_preload_list_through_interpolation() -> None:
    assert PASS_THROUGH in _entries(_load_yaml(HOME)['services']['api'])


def test_the_value_of_the_shell_reaches_the_api_and_the_engine_alike() -> None:
    services = render({'OP_MODEL_PRELOAD': 'pe_text_encoder'})
    assert services['api-py']['environment']['OP_MODEL_PRELOAD'] == 'pe_text_encoder'
    assert services['frame-engine']['environment']['OP_FRAME_ENGINE_PRELOAD'] == 'pe_text_encoder'


@pytest.mark.parametrize(
    ('encoder', 'faces'), [('mobileclip', 'true'), ('pe', 'false'), ('pe', 'true')]
)
def test_with_no_start_list_written_the_app_names_what_the_compose_engine_loads(
    monkeypatch: pytest.MonkeyPatch, encoder: str, faces: str
) -> None:
    monkeypatch.delenv('OP_MODEL_PRELOAD', raising=False)
    monkeypatch.setattr(ServedModels, 'CORE_ENCODER', encoder, raising=False)
    monkeypatch.setenv('OP_FACES_ENABLED', faces)

    assert model_residency.preloaded_models() == frozenset(default_model_preload())
