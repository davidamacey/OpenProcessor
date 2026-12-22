"""A detector is scored over the engine's tensor ``ModelInfer``: the bake-off
backend and the trainer's incumbent comparison address the engine, against a real gRPC
engine that holds each request to the contract's tensor rules (``tests/clients/_engine_server.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import grpc
import numpy as np
import pytest
from clients._engine_server import PE_IMAGE, YOLO, Running

from scripts.curation.bakeoff.backends.engine_model import EngineYoloDetector, ModelNotServedError


if TYPE_CHECKING:
    from pathlib import Path


def _loaded(engine: Running, name: str = YOLO) -> None:
    engine.engine.states[name] = 'READY'


def test_a_detector_is_scored_on_the_engine_with_uint8_pixels(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _loaded(engine)
    rows = np.zeros((300, 6), dtype=np.float32)
    rows[0] = (64, 160, 320, 480, 0.9, 2)  # letterbox pixels of a 640x320 image: pad_y 160
    engine.engine.results[YOLO] = rows
    detector = EngineYoloDetector(model=YOLO, conf=0.5)

    found = detector.detect(np.full((320, 640, 3), 90, dtype=np.uint8))

    (request,) = engine.engine.infers
    assert request.model_name == YOLO
    assert request.inputs[0].datatype == 'UINT8'
    assert list(request.inputs[0].shape) == [1, 3, 640, 640]
    assert len(found) == 1
    assert found[0].class_id == 2


def test_a_detector_the_engine_cannot_load_is_refused_with_the_address(
    engine: Running,
) -> None:
    engine.engine.load_error[YOLO] = (grpc.StatusCode.RESOURCE_EXHAUSTED, 'the card is full')
    with pytest.raises(ModelNotServedError, match=engine.url):
        EngineYoloDetector(model=YOLO)


def test_the_cluster_sample_embeds_on_the_engine(
    engine: Running, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from PIL import Image

    from scripts.curation.bakeoff import sample

    engine.engine.states[PE_IMAGE] = 'READY'
    path = tmp_path / 'a.jpg'
    Image.new('RGB', (64, 64), (10, 20, 30)).save(path)

    sample._embed([path])

    assert [r.model_name for r in engine.engine.infers] == [PE_IMAGE]
