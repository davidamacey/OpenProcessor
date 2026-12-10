"""The tensor backend scores a model that is READY on its server, or refuses with the reason; every call is bounded."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import tritonclient.grpc as grpcclient

from scripts.curation.bakeoff.backends import engine_model
from scripts.curation.bakeoff.backends.engine_model import EngineYoloDetector, ModelNotServedError


class _Client:
    def __init__(self, *, ready: bool, datatype: str = 'FP32') -> None:
        self.ready = ready
        self.datatype = datatype
        self.timeouts: dict[str, float | None] = {}

    def get_model_metadata(self, name: str, client_timeout: float | None = None) -> Any:
        self.timeouts['metadata'] = client_timeout
        return SimpleNamespace(inputs=[SimpleNamespace(name='images', datatype=self.datatype)])

    def is_model_ready(self, name: str, client_timeout: float | None = None) -> bool:
        self.timeouts['ready'] = client_timeout
        return self.ready

    def infer(
        self, name: str, inputs: list[Any], outputs: list[Any], client_timeout: float | None = None
    ) -> Any:
        self.timeouts['infer'] = client_timeout
        raise ConnectionAbortedError('stop after the call')


def _patch(monkeypatch: pytest.MonkeyPatch, client: _Client) -> None:
    monkeypatch.setattr(grpcclient, 'InferenceServerClient', lambda **_k: client)
    monkeypatch.setattr(engine_model, 'frame_engine_url', lambda: 'engine:4613')


def test_a_model_not_ready_on_the_engine_is_refused_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _Client(ready=False)
    _patch(monkeypatch, client)
    with pytest.raises(ModelNotServedError, match='not READY on the engine at engine:4613'):
        EngineYoloDetector(model='cars_det')
    assert client.timeouts['ready'] == engine_model.READY_TIMEOUT_S


def test_a_ready_model_is_called_with_a_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Client(ready=True)
    _patch(monkeypatch, client)
    detector = EngineYoloDetector(model='cars_det')
    with pytest.raises(ConnectionAbortedError):
        detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
    assert client.timeouts['infer'] == engine_model.INFER_TIMEOUT_S


def test_pixels_the_model_cannot_take_are_refused_before_the_first_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, _Client(ready=True, datatype='INT64'))
    with pytest.raises(ModelNotServedError, match='INT64'):
        EngineYoloDetector(model='cars_det')
