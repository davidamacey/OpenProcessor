"""The incumbent comparison reads the fused ``output0`` tensor and maps its letterbox-pixel
boxes back to the image's pixels."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import incumbent_compare
import numpy as np
import pytest
import tritonclient.grpc as grpcclient
from tritonclient.utils import InferenceServerException


if TYPE_CHECKING:
    from pathlib import Path


class _Result:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self._outputs = outputs

    def as_numpy(self, name: str) -> np.ndarray | None:
        return self._outputs.get(name)


class _Engine:
    """The frame engine's gRPC tensor API: the model's input datatype, and what one inference returns."""

    def __init__(
        self,
        datatype: str,
        outputs: dict[str, np.ndarray] | None = None,
        error: InferenceServerException | None = None,
    ) -> None:
        self.datatype = datatype
        self.outputs = outputs or {}
        self.error = error
        self.sent: list[Any] = []
        self.requested: list[str] = []

    def get_model_metadata(
        self, _model: str, client_timeout: float | None = None, headers: Any = None
    ) -> Any:
        return SimpleNamespace(inputs=[SimpleNamespace(name='images', datatype=self.datatype)])

    def infer(
        self,
        _model: str,
        inputs: list[Any],
        outputs: list[Any],
        client_timeout: float | None = None,
        headers: Any = None,
    ) -> _Result:
        if self.error is not None:
            raise self.error
        self.sent.extend(inputs)
        self.requested.extend(o.name() for o in outputs)
        return _Result(self.outputs)


def _serve(monkeypatch: pytest.MonkeyPatch, engine: _Engine) -> None:
    monkeypatch.setattr(grpcclient, 'InferenceServerClient', lambda **_k: engine)


def _image(tmp_path: Path, w: int, h: int) -> Path:
    import cv2

    path = tmp_path / 'img.jpg'
    cv2.imwrite(str(path), np.full((h, w, 3), 90, dtype=np.uint8))
    return path


def test_the_request_asks_for_output0_and_boxes_return_in_image_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = np.zeros((1, 300, 6), dtype=np.float32)
    # Letterbox pixels of a 1000x500 image in a 640 frame: scale 0.64, 160 px of vertical pad.
    rows[0, 0] = (64, 200, 320, 360, 0.9, 2)
    rows[0, 1] = (10, 10, 50, 50, 0.0, 1)  # padding: score 0
    engine = _Engine('FP32', {'output0': rows})
    _serve(monkeypatch, engine)

    (dets,) = incumbent_compare.run_incumbent_inference([_image(tmp_path, 1000, 500)], 'incumbent')

    assert engine.requested == ['output0']
    assert len(dets) == 1
    assert dets[0][:4] == pytest.approx((100.0, 62.5, 500.0, 312.5))
    assert dets[0][4] == pytest.approx(0.9)
    assert dets[0][5] == 2


def test_a_uint8_incumbent_is_sent_uint8_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _Engine('UINT8', {'output0': np.zeros((1, 1, 6), dtype=np.float32)})
    _serve(monkeypatch, engine)

    incumbent_compare.run_incumbent_inference([_image(tmp_path, 640, 640)], 'incumbent')

    (tensor,) = engine.sent
    assert tensor.datatype() == 'UINT8'
    assert len(tensor._raw_content) == 3 * 640 * 640  # one byte a value


def test_an_input_dtype_the_comparison_cannot_feed_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _Engine('INT64'))

    with pytest.raises(incumbent_compare.IncumbentInferenceError, match='INT64'):
        incumbent_compare.run_incumbent_inference([_image(tmp_path, 640, 640)], 'incumbent')


def test_an_inference_error_fails_the_comparison_instead_of_an_empty_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _Engine('FP32', error=InferenceServerException('engine down')))

    with pytest.raises(incumbent_compare.IncumbentInferenceError):
        incumbent_compare.run_incumbent_inference([_image(tmp_path, 640, 640)], 'incumbent')


def test_a_failed_incumbent_sweep_propagates_to_the_trainer_eval_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> list[Any]:
        raise incumbent_compare.IncumbentInferenceError('x')

    image = _image(tmp_path, 64, 64)
    monkeypatch.setattr(incumbent_compare, 'resolve_incumbent_model_name', lambda: 'incumbent')
    monkeypatch.setattr(incumbent_compare, 'list_test_images', lambda _p: ([image], [image]))
    monkeypatch.setattr(incumbent_compare, 'run_incumbent_inference', boom)

    with pytest.raises(incumbent_compare.IncumbentInferenceError):
        incumbent_compare.build_compare_block(
            save_dir=tmp_path,
            candidate_per_class=[],
            candidate_summary={},
            data_yaml_path=tmp_path / 'data.yaml',
        )


def test_a_model_without_output0_fails_the_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _Engine('FP32', {'det_boxes': np.zeros((1, 0, 6), dtype=np.float32)}))

    with pytest.raises(incumbent_compare.IncumbentInferenceError, match='output0'):
        incumbent_compare.run_incumbent_inference([_image(tmp_path, 640, 640)], 'old')
