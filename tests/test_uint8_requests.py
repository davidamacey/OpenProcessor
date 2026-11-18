"""Detector and PE requests carry uint8 pixels; the engines normalize (#214)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.clients.triton_pool_core import uint8_images_input


class TestUint8ImagesInput:
    def test_datatype_shape_and_bytes(self) -> None:
        pixels = np.random.default_rng(0).integers(0, 256, (2, 3, 8, 8), dtype=np.uint8)
        inp = uint8_images_input(pixels)
        assert inp.name() == 'images'
        assert inp.datatype() == 'UINT8'
        assert inp.shape() == [2, 3, 8, 8]
        assert len(inp._get_content()) == pixels.nbytes  # one byte per pixel, a quarter of FP32

    def test_non_contiguous_view_is_copied_in_order(self) -> None:
        pixels = np.arange(2 * 3 * 4 * 4, dtype=np.uint8).reshape(2, 4, 4, 3).transpose(0, 3, 1, 2)
        inp = uint8_images_input(pixels)
        assert bytes(inp._get_content()) == np.ascontiguousarray(pixels).tobytes()

    @pytest.mark.parametrize('dtype', [np.float32, np.float16, np.int32])
    def test_refuses_anything_but_uint8(self, dtype: Any) -> None:
        with pytest.raises(TypeError, match='uint8'):
            uint8_images_input(np.zeros((1, 3, 4, 4), dtype=dtype))
