"""A detector of a native family is scored over the engine's tensor ``ModelInfer``, not Triton's: the bake-off
backend and the trainer's incumbent comparison address the model through the one resolver, against a real gRPC
engine that holds each request to the contract's tensor rules (``tests/clients/_engine_server.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from clients._engine_server import PE_IMAGE, YOLO, Running

from scripts.curation.bakeoff.backends.triton_trt import ModelNotServedError, TritonYoloDetector


if TYPE_CHECKING:
    from pathlib import Path


def _loaded(engine: Running, name: str = YOLO) -> None:
    engine.engine.states[name] = 'READY'


def test_a_native_detector_is_scored_on_the_engine_with_uint8_pixels(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _loaded(engine)
    rows = np.zeros((300, 6), dtype=np.float32)
    rows[0] = (64, 160, 320, 480, 0.9, 2)  # letterbox pixels of a 640x320 image: pad_y 160
    engine.engine.results[YOLO] = rows
    # Triton's address is unreachable: the call must not go there
    detector = TritonYoloDetector(url='127.0.0.1:1', model=YOLO, conf=0.5)

    found = detector.detect(np.full((320, 640, 3), 90, dtype=np.uint8))

    (request,) = engine.engine.infers
    assert request.model_name == YOLO
    assert request.inputs[0].datatype == 'UINT8'
    assert list(request.inputs[0].shape) == [1, 3, 640, 640]
    assert len(found) == 1
    assert found[0].class_id == 2


def test_a_native_detector_the_engine_has_not_loaded_is_refused_with_the_address(
    engine: Running,
) -> None:
    with pytest.raises(ModelNotServedError, match=engine.url):
        TritonYoloDetector(url='127.0.0.1:1', model=YOLO)


def test_a_model_of_another_family_still_goes_to_the_triton_address(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tritonclient.grpc as grpcclient

    urls: list[str] = []

    class _Triton:
        def __init__(self, *, url: str) -> None:
            urls.append(url)

        def is_model_ready(self, *_a: object, **_k: object) -> bool:
            return False

    monkeypatch.setattr(grpcclient, 'InferenceServerClient', _Triton)
    # pe is not among the native families here: its calls are Triton's
    with pytest.raises(ModelNotServedError):
        TritonYoloDetector(url='triton:8001', model='pe_image_encoder')
    assert urls == ['triton:8001']
    assert engine.engine.calls == []


def test_the_cluster_sample_embeds_on_the_engine_when_pe_is_native(
    engine: Running, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from PIL import Image

    from scripts.curation.bakeoff import sample

    monkeypatch.setenv('OP_FRAME_ENGINE_NATIVE_FAMILIES', 'yolo,clip,pe')
    engine.engine.states[PE_IMAGE] = 'READY'
    path = tmp_path / 'a.jpg'
    Image.new('RGB', (64, 64), (10, 20, 30)).save(path)

    sample._embed([path], '127.0.0.1:1')

    assert [r.model_name for r in engine.engine.infers] == [PE_IMAGE]
