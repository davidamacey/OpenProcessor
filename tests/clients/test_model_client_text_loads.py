"""The MobileCLIP text tower loads on the first ``encode_text`` of the sync client, on a real gRPC engine front."""

from __future__ import annotations

from typing import TYPE_CHECKING

import grpc
import numpy as np
import pytest
from clients._engine_server import CLIP_TEXT, Running

from src.clients.model_client import ModelClient
from src.clients.model_client_manager import ModelClientManager


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def sync_clients() -> Iterator[None]:
    yield
    ModelClientManager.close_sync_clients()


def _encode(engine: Running) -> np.ndarray:
    client = ModelClient(engine.url, retry_base_delay=0)
    return client.encode_text(np.ones((1, 77), dtype=np.int64))


def _runs(engine: Running) -> list[str]:
    return [call for call, name in engine.engine.calls if name == CLIP_TEXT and call != 'ready']


def test_a_cold_text_model_is_refused_once_then_loaded_and_asked_again(
    engine: Running, sync_clients: None
) -> None:
    assert _encode(engine).shape == (512,)
    assert _runs(engine) == ['infer', 'load', 'infer']


def test_a_cold_text_model_behind_an_outage_that_used_up_the_retries_is_loaded(
    engine: Running, sync_clients: None
) -> None:
    engine.engine.unready_infer[CLIP_TEXT] = (grpc.StatusCode.UNAVAILABLE, 'socket closed')

    assert _encode(engine).shape == (512,)
    assert _runs(engine) == ['infer'] * 4 + ['load', 'infer']
