"""The trainer's incumbent comparison asks the server that holds the incumbent: a native detector is probed and
scored on the frame engine over gRPC (``docker/trainer/incumbent_compare.py``), against a real gRPC engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from clients._engine_server import YOLO, Running


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'docker' / 'trainer'))
import incumbent_compare


def _image(tmp_path: Path, w: int, h: int) -> Path:
    import cv2

    path = tmp_path / 'img.jpg'
    cv2.imwrite(str(path), np.full((h, w, 3), 90, dtype=np.uint8))
    return path


def test_a_native_incumbent_is_found_ready_on_the_engine_and_triton_is_not_asked(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    import requests

    monkeypatch.setenv('OP_TRAIN_INCUMBENT_MODELS', YOLO)
    monkeypatch.setattr(requests, 'post', lambda *_a, **_k: pytest.fail('Triton was asked'))
    assert incumbent_compare.resolve_incumbent_model_name() is None  # not loaded yet
    engine.engine.states[YOLO] = 'READY'
    assert incumbent_compare.resolve_incumbent_model_name() == YOLO


def test_an_engine_that_cannot_be_asked_leaves_no_incumbent(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_TRAIN_INCUMBENT_MODELS', YOLO)
    engine.stop()
    assert incumbent_compare.resolve_incumbent_model_name() is None


def test_a_native_incumbent_is_scored_with_uint8_pixels_and_its_boxes_return_in_image_pixels(
    engine: Running, tmp_path: Path
) -> None:
    engine.engine.states[YOLO] = 'READY'
    rows = np.zeros((300, 6), dtype=np.float32)
    # letterbox pixels of a 1000x500 image in a 640 frame: scale 0.64, 80 px of vertical pad
    rows[0] = (64, 200, 320, 360, 0.9, 2)
    rows[1] = (10, 10, 50, 50, 0.0, 1)  # padding row: score 0
    engine.engine.results[YOLO] = rows

    (found,) = incumbent_compare.run_incumbent_inference([_image(tmp_path, 1000, 500)], YOLO)

    (request,) = engine.engine.infers
    assert (request.inputs[0].datatype, list(request.inputs[0].shape)) == (
        'UINT8',
        [1, 3, 640, 640],
    )
    assert len(found) == 1
    assert found[0][:4] == pytest.approx((100.0, 62.5, 500.0, 312.5))
    assert found[0][4] == pytest.approx(0.9)
    assert found[0][5] == 2


def test_an_engine_refusal_fails_the_comparison_instead_of_an_empty_result(
    engine: Running, tmp_path: Path
) -> None:
    # the model is not loaded: the engine refuses the call
    with pytest.raises(incumbent_compare.IncumbentInferenceError):
        incumbent_compare.run_incumbent_inference([_image(tmp_path, 640, 640)], YOLO)
