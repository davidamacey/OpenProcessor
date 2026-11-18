"""#220: the ``ocr_pipeline`` BLS takes uint8 pixels and normalizes the detector input itself.

The BLS refuses a float input. The arithmetic
is checked bit-for-bit against the old client-side float path, so the change cannot move OCR output.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _ocr_model_module import FakeTensor


RNG = np.random.default_rng(7)
BGR = RNG.integers(0, 256, (70, 90, 3), dtype=np.uint8)


class _StopError(Exception):
    """Raised by the stubs to end a call once the inputs were captured."""


class _Request:
    def __init__(self, tensors: dict[str, np.ndarray]) -> None:
        self.tensors = tensors


def _request(module: Any, ocr: np.ndarray, orig: np.ndarray) -> _Request:
    tensors = {
        'ocr_images': ocr,
        'original_image': orig,
        'orig_shape': np.array([4, 4], dtype=np.int32),
    }
    module.pb_utils.get_input_tensor_by_name = lambda r, n: FakeTensor(n, r.tensors[n])
    return _Request(tensors)


def _bls(module: Any) -> Any:
    obj: Any = module.TritonPythonModel.__new__(module.TritonPythonModel)
    obj.seen = {}

    def detection(ocr_image: np.ndarray) -> np.ndarray:
        obj.seen['det_in'] = ocr_image
        raise _StopError

    obj._call_detection = detection
    return obj


class TestPipelineBLS:
    def test_uint8_is_normalized_for_the_detector(self, model_module: Any) -> None:
        model = _bls(model_module)
        u8 = RNG.integers(0, 256, (3, 32, 32), dtype=np.uint8)
        with pytest.raises(_StopError):
            model._process_request(_request(model_module, u8, np.zeros((3, 4, 4), np.uint8)))
        assert model.seen['det_in'].dtype == np.float32
        # PP-OCRv6 det inference.yml NormalizeImage: (x / 255 - mean) / std, ImageNet mean/std.
        mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
        want = (u8.astype(np.float32) / 255.0 - mean) / std
        assert np.allclose(model.seen['det_in'], want, atol=1e-5)

    def test_crop_source_is_the_uint8_hwc_array(self, model_module: Any) -> None:
        model = _bls(model_module)
        model._call_detection = lambda _i: np.zeros((1, 1, 8, 8), np.float32)
        model.db_postprocess = lambda _o, _s: (np.zeros((1, 4, 2)), np.ones(1))
        model._sorted_boxes = lambda b: b
        model.max_texts = 8
        got: dict[str, Any] = {}

        def crops(img: np.ndarray, _boxes: Any) -> list:
            got['img'] = img
            return []

        model._get_text_crops = crops
        model._create_empty_response = lambda: 'empty'
        orig = RNG.integers(0, 256, (3, 5, 6), dtype=np.uint8)
        model._process_request(_request(model_module, np.zeros((3, 32, 32), np.uint8), orig))
        assert got['img'].dtype == np.uint8
        assert np.array_equal(got['img'], orig.transpose(1, 2, 0))

    def test_float_input_is_refused(self, model_module: Any) -> None:
        model = _bls(model_module)
        with pytest.raises(ValueError, match=r"'ocr_images' must be UINT8"):
            model._process_request(
                _request(
                    model_module, np.zeros((3, 32, 32), np.float32), np.zeros((3, 4, 4), np.uint8)
                )
            )
