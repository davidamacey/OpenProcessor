"""The GPU tier runs only when asked for with ``-m gpu`` (the rule is in ``tests/_tiers.py``): it
needs a running frame engine, which no offline gate has.

A module names the environment variables it cannot run without in ``REQUIRED_INPUTS``; they are checked before
the engine is asked for anything, so a missing one is reported by name even when the engine is slow or away.

A module names the models it calls in ``ENGINE_MODELS``. The engine preloads what an install of its card preloads
(``scripts/test/lib/card_residency.sh``; on a 12 GB card the ``small`` footprint's short list), so the module loads
the others first, as a client does (``src/clients/model_residency.py``). At its
end every model that became READY while it ran is unloaded again, whoever loaded it: the module, or the stack's API
loading on demand for a route the module called (``/analyze`` loads the OCR pair). So each module, and the tier after
``py-gpu`` on the same stack, has the card the footprint leaves it (the idle unload of a home install, which comes only
after ``OP_MODEL_IDLE_UNLOAD_S``). RR13: the OCR pair ``/analyze`` had loaded stayed READY, and a minute later the
rust-stack tier's load of the PE crop encoder was refused for the card's memory. A load the engine refuses fails the
module; nothing is skipped.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import pytest
from _tiers import deselect_unless_asked

from src.config.engine_client import engine_headers


if TYPE_CHECKING:
    from collections.abc import Iterator

#: tritonclient ``client_timeout`` of a model load (a TensorRT engine of a few hundred MB loads in seconds).
LOAD_TIMEOUT_S = 300.0


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    deselect_unless_asked(config, items, 'gpu')


@pytest.fixture(scope='module', autouse=True)
def gpu_inputs(request: pytest.FixtureRequest) -> None:
    for name in getattr(request.module, 'REQUIRED_INPUTS', ()):
        if not os.environ.get(name):
            pytest.fail(f'{name} is not set (docstring)')


@pytest.fixture(scope='module', autouse=True)
def engine_models(request: pytest.FixtureRequest, gpu_inputs: None) -> Iterator[None]:
    from tritonclient.grpc import InferenceServerClient

    url = os.environ.get('OP_TEST_MODEL_GRPC') or os.environ.get('OP_TEST_FRAME_ENGINE_GRPC')
    if not url:
        pytest.fail(
            'GPU tier needs the engine gRPC address in OP_TEST_MODEL_GRPC or OP_TEST_FRAME_ENGINE_GRPC'
        )
    client = InferenceServerClient(url=url)
    before = _ready(client)
    try:
        for name in dict.fromkeys(n for n in getattr(request.module, 'ENGINE_MODELS', ()) if n):
            if not client.is_model_ready(name, headers=engine_headers()):
                client.load_model(name, client_timeout=LOAD_TIMEOUT_S, headers=engine_headers())
            assert client.is_model_ready(name, headers=engine_headers()), (
                f'{name} is not ready on {url}'
            )
        yield
    finally:
        for name in sorted(_ready(client) - before):
            client.unload_model(name, headers=engine_headers())


def _ready(client: Any) -> frozenset[str]:
    """The models READY on the engine (the KServe repository index)."""
    return frozenset(
        m.name
        for m in client.get_model_repository_index(headers=engine_headers()).models
        if m.state == 'READY'
    )
