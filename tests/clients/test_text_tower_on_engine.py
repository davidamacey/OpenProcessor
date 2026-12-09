"""A text tower of a native family is called on the frame engine's tensor front, any other on Triton.

The engine is a real gRPC server (``tests/clients/_engine_server.py``) that holds every request to the
tensor rules of ``contracts/json/frame_engine_v1.json`` (``tensor_models``, ``tensor_request_rules``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tritonclient.grpc as grpcclient
from clients._engine_server import CLIP_TEXT, PE_TEXT, Running
from tritonclient.utils import InferenceServerException

from src.clients import model_server
from src.clients.pe_text_backends import PE_TEXT_INPUT, PE_TEXT_OUTPUT, TritonTextBackend
from src.clients.triton_client_manager import TritonClientManager
from src.services import sync_triton


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def sync_clients() -> Iterator[None]:
    sync_triton._triton_client.cache_clear()
    yield
    TritonClientManager.close_sync_clients()
    sync_triton._triton_client.cache_clear()


def test_a_native_text_tower_is_called_on_the_engine_and_the_request_meets_the_contract(
    engine: Running, sync_clients: None
) -> None:
    engine.engine.states[CLIP_TEXT] = 'READY'
    assert sync_triton.routed_url(CLIP_TEXT) == engine.url
    tokens = np.arange(77, dtype=np.int64).reshape(1, 77)
    vector = sync_triton.routed_triton_client(CLIP_TEXT).encode_text(tokens)
    assert vector.shape == (512,)
    (request,) = engine.engine.infers  # the engine's own tensor rules accepted it
    assert request.model_name == CLIP_TEXT
    assert (request.inputs[0].name, request.inputs[0].datatype, list(request.inputs[0].shape)) == (
        'text_tokens',
        'INT64',
        [1, 77],
    )


def test_a_text_tower_of_a_family_that_is_not_native_still_routes_to_triton(
    engine: Running, sync_clients: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Router:
        def choose(self, *_models: str) -> Any:
            return type('Route', (), {'url': 'triton-server:8001'})()

    monkeypatch.setattr(sync_triton, '_process_router', lambda: Router())
    assert sync_triton.routed_url(PE_TEXT) == 'triton-server:8001'


def test_the_pe_text_backend_on_the_engine_meets_the_contract_and_a_wrong_dtype_is_refused(
    engine: Running, sync_clients: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(model_server.NATIVE_FAMILIES_ENV, 'pe')
    engine.engine.states[PE_TEXT] = 'READY'
    from src.clients.pe_encoder import PEEncoder

    encoder = PEEncoder(text_triton_model=PE_TEXT)
    backend = TritonTextBackend(encoder._make_triton_client, PE_TEXT)
    out = backend.encode(np.ones((3, 9), dtype=np.int64))
    assert out.shape == (3, 1024)
    request = engine.engine.infers[-1]
    assert (request.inputs[0].name, list(request.inputs[0].shape)) == (PE_TEXT_INPUT, [3, 9])
    assert request.outputs[0].name == PE_TEXT_OUTPUT
    wrong = grpcclient.InferInput(PE_TEXT_INPUT, [3, 9], 'INT32')
    wrong.set_data_from_numpy(np.ones((3, 9), dtype=np.int32))
    with pytest.raises(InferenceServerException, match="data-type is 'INT32'"):
        encoder._make_triton_client().infer(
            PE_TEXT, [wrong]
        )  # the contract's datatype rule is live


def test_the_embedding_service_client_is_the_engines_for_a_native_text_tower(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from src.services.embedding import EmbeddingService

    urls: list[str] = []

    async def get_async_client(url: str) -> Any:
        urls.append(url)
        return object()

    monkeypatch.setattr(TritonClientManager, 'get_async_client', get_async_client)
    monkeypatch.setenv('CLIP_TEXT_MODEL', CLIP_TEXT)
    asyncio.run(EmbeddingService()._get_client())
    assert urls == [engine.url]
