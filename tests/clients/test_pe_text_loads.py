"""The PE text tower loads on the query that needs it, on a real gRPC engine front.

``pe_text_encoder`` is in the start list of the PE library alone: a MobileCLIP library with workspaces never
starts with it, and an idle unload or an eviction takes it off any card.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from clients._engine_server import PE_TEXT, Running

from src.clients.model_client_manager import ModelClientManager
from src.clients.pe_encoder import PEEncoder
from src.services.models import residency


if TYPE_CHECKING:
    from collections.abc import Iterator

OCR_DET = 'paddleocr_det_trt_uint8'


@pytest.fixture
def sync_clients() -> Iterator[None]:
    yield
    ModelClientManager.close_sync_clients()


def _encoder(**kwargs: Any) -> PEEncoder:
    encoder = PEEncoder(**kwargs)
    encoder._text_tokenizer = lambda queries: np.ones((len(queries), 4), dtype=np.int64)
    return encoder


def test_a_tower_nobody_loaded_is_ready_and_the_first_query_loads_it(
    engine: Running, sync_clients: None
) -> None:
    encoder = _encoder()
    assert encoder.ensure_text_ready() is True
    # the readiness probe runs on the event loop, so it loads nothing
    assert ('load', PE_TEXT) not in engine.engine.calls

    assert encoder.encode_text(['a white van']).shape == (1, 1024)
    assert engine.engine.states[PE_TEXT] == 'READY'


def test_a_tower_unloaded_after_a_query_is_loaded_again(
    engine: Running, sync_clients: None
) -> None:
    encoder = _encoder()
    encoder.ensure_text_ready()
    encoder.encode_text(['a white van'])
    engine.engine.states[PE_TEXT] = 'UNAVAILABLE'
    engine.engine.reasons[PE_TEXT] = 'unloaded'

    assert encoder.encode_text(['a red van']).shape == (1, 1024)
    assert engine.engine.calls.count(('load', PE_TEXT)) == 2


def test_a_full_card_unloads_an_idle_model_for_the_text_tower(
    engine: Running, sync_clients: None
) -> None:
    engine.engine.states[OCR_DET] = 'READY'
    engine.engine.last_inference[OCR_DET] = int((time.time() - 600) * 1000)
    engine.engine.capacity = 1
    encoder = _encoder(make_room=residency.make_room_sync(engine.url))

    encoder.ensure_text_ready()
    assert encoder.encode_text(['a white van']).shape == (1, 1024)
    assert ('unload', OCR_DET) in engine.engine.calls


@pytest.mark.parametrize(
    ('state', 'reason'),
    [(None, ''), ('UNAVAILABLE', 'model file missing')],
    ids=['not in the repository', 'a load that failed'],
)
def test_a_tower_that_cannot_load_is_not_ready(
    engine: Running, sync_clients: None, state: str | None, reason: str
) -> None:
    if state is None:
        del engine.engine.states[PE_TEXT]
    else:
        engine.engine.states[PE_TEXT] = state
        engine.engine.reasons[PE_TEXT] = reason

    assert _encoder().ensure_text_ready() is False


def test_warming_up_at_start_loads_no_model(engine: Running, sync_clients: None) -> None:
    encoder = _encoder()
    encoder.warm_text_encoder()
    encoder.prime_text_backend()

    assert ('load', PE_TEXT) not in engine.engine.calls
    assert engine.engine.infers == []
