"""#220: the OCR pipeline takes uint8 pixels (a quarter of the bytes) from both callers.

``ocr_images`` and ``original_image`` are sent as UINT8 CHW BGR; the ``ocr_pipeline`` BLS
normalizes the detector input itself. A pipeline model still declaring FP32 is refused with the
repair command (no FP32 fallback). The arithmetic is checked bit-for-bit against the old
client-side float path, so the change cannot move OCR output.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest
from _ocr_model_module import FakeTensor
from PIL import Image

from src.clients.triton_pool_core import AsyncTritonPool
from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer


RNG = np.random.default_rng(7)
BGR = RNG.integers(0, 256, (70, 90, 3), dtype=np.uint8)


class _StopError(Exception):
    """Raised by the stubs to end a call once the inputs were captured."""


class _MetaClient:
    def __init__(self) -> None:
        self.calls = 0

    async def get_model_metadata(self, _name: str, **_kw: Any) -> dict[str, Any]:
        self.calls += 1
        return {
            'inputs': [
                {'name': 'ocr_images', 'datatype': 'UINT8'},
                {'name': 'original_image', 'datatype': 'FP32'},
            ]
        }


def _pool(monkeypatch: pytest.MonkeyPatch) -> tuple[AsyncTritonPool, _MetaClient]:
    async def _loaded(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr('src.clients.triton_pool_core.ensure_loaded', _loaded)
    pool = AsyncTritonPool(pool_size=1)
    meta = _MetaClient()
    pool._clients = [meta]
    pool._lock = asyncio.Lock()
    pool._initialized = True
    return pool, meta


class TestPoolDatatypeByInput:
    def test_reads_the_named_input_and_caches_per_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pool, meta = _pool(monkeypatch)

        async def run() -> list[str]:
            return [
                await pool.get_model_input_datatype('m', input_name='ocr_images'),
                await pool.get_model_input_datatype('m', input_name='original_image'),
                await pool.get_model_input_datatype('m', input_name='original_image'),
            ]

        assert asyncio.run(run()) == ['UINT8', 'FP32', 'FP32']
        assert meta.calls == 2

    def test_missing_input_names_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pool, _ = _pool(monkeypatch)
        with pytest.raises(ValueError, match='nope'):
            asyncio.run(pool.get_model_input_datatype('m', input_name='nope'))


class _PoolStub:
    def __init__(self, datatype: str) -> None:
        self.datatype = datatype
        self.sent: list[Any] = []

    async def get_model_input_datatype(self, _m: str, *, input_name: str) -> str:
        return self.datatype

    async def infer(self, _m: str, inputs: list, outputs: list) -> Any:
        self.sent = inputs
        raise _StopError


def _recognizer(datatype: str) -> tuple[PaddleOcrTextRecognizer, _PoolStub]:
    pool = _PoolStub(datatype)
    rec = PaddleOcrTextRecognizer.__new__(PaddleOcrTextRecognizer)
    rec.triton_pool = pool  # type: ignore[assignment]
    rec.model_name = 'ocr_pipeline'
    return rec, pool


class TestWorkerClient:
    IMG = Image.fromarray(BGR[:, :, ::-1])

    def test_preprocess_is_uint8_bgr_chw(self) -> None:
        rec, _ = _recognizer('UINT8')
        det, orig, shape = rec._preprocess(self.IMG)
        assert det.dtype == np.uint8
        assert orig.dtype == np.uint8
        assert np.array_equal(orig, BGR.transpose(2, 0, 1))
        assert shape.tolist() == [70, 90]

    def test_sends_uint8(self) -> None:
        rec, pool = _recognizer('UINT8')
        with pytest.raises(_StopError):
            asyncio.run(rec._infer_lines(self.IMG))
        assert [i.datatype() for i in pool.sent[:2]] == ['UINT8', 'UINT8']

    def test_fp32_pipeline_is_refused(self) -> None:
        rec, pool = _recognizer('FP32')
        with pytest.raises(ValueError, match='models repair'):
            asyncio.run(rec._infer_lines(self.IMG))
        assert pool.sent == []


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
