"""The Triton backend scores a model that is READY there, or refuses with the reason; every call is bounded."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import tritonclient.grpc as grpcclient

from scripts.curation.bakeoff.backends import triton_trt
from scripts.curation.bakeoff.backends.triton_trt import ModelNotServedError, TritonYoloDetector


class _Client:
    def __init__(self, *, ready: bool) -> None:
        self.ready = ready
        self.timeouts: dict[str, float | None] = {}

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


def test_a_model_not_ready_on_triton_is_refused_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _Client(ready=False)
    _patch(monkeypatch, client)
    with pytest.raises(ModelNotServedError, match='OP_FRAME_ENGINE_NATIVE_FAMILIES'):
        TritonYoloDetector(url='triton:8001', model='cars_det')
    assert client.timeouts['ready'] == triton_trt.READY_TIMEOUT_S


def test_a_ready_model_is_called_with_a_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Client(ready=True)
    _patch(monkeypatch, client)
    detector = TritonYoloDetector(url='triton:8001', model='cars_det')
    with pytest.raises(ConnectionAbortedError):
        detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
    assert client.timeouts['infer'] == triton_trt.INFER_TIMEOUT_S
