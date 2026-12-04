"""The served config of a promoted detector and its labels file.

Pure rendering tests: no file I/O, no Triton. The shipped Triton image carries the TensorRT
backend only (``Dockerfile.triton``), so a promoted model is a ``tensorrt_plan`` model rendered by
the one fused-detector renderer the export toolchain uses too. The promote state machine is
covered in tests/curation/triton_promote/.
"""

from __future__ import annotations

import pytest

from src.domain.fused_detector_config import render_fused_config
from src.services.training.yolo_triton_config import (
    DEFAULT_INPUT_SIZE,
    DEFAULT_MAX_BATCH,
    render_labels_file,
)


# =============================================================================
# render_fused_config
# =============================================================================


class TestRenderConfig:
    def test_defaults_emit_yolo26_shape(self) -> None:
        """A promoted detector is a TensorRT plan with the fused uint8-in, [300, 6]-out IO."""
        out = render_fused_config('cars__det', DEFAULT_MAX_BATCH)
        assert 'name: "cars__det"' in out
        assert 'platform: "tensorrt_plan"' in out
        assert 'backend:' not in out
        assert 'onnxruntime' not in out
        assert 'execution_accelerators' not in out
        assert f'max_batch_size: {DEFAULT_MAX_BATCH}' in out
        assert 'name: "images"\n    data_type: TYPE_UINT8' in out
        assert f'dims: [ 3, {DEFAULT_INPUT_SIZE}, {DEFAULT_INPUT_SIZE} ]' in out
        assert 'name: "output0"\n    data_type: TYPE_FP32\n    dims: [ 300, 6 ]' in out

    def test_custom_max_batch_appears_in_output(self) -> None:
        out = render_fused_config('m1', 16)
        assert 'max_batch_size: 16' in out
        assert 'preferred_batch_size: [ 8, 16 ]' in out

    def test_input_size_override(self) -> None:
        out = render_fused_config('m1', 8, input_size=1280)
        assert 'dims: [ 3, 1280, 1280 ]' in out

    @pytest.mark.parametrize(('max_batch', 'input_size'), [(0, 640), (-1, 640), (8, 0)])
    def test_rejects_invalid_dims(self, max_batch: int, input_size: int) -> None:
        with pytest.raises(ValueError, match='must be'):
            render_fused_config('m1', max_batch, input_size=input_size)


# =============================================================================
# render_labels_file
# =============================================================================


class TestRenderLabelsFile:
    def test_simple_contiguous(self) -> None:
        out = render_labels_file({0: 'pickup', 1: 'sedan', 2: 'license_plate'})
        assert out.splitlines() == ['pickup', 'sedan', 'license_plate']

    def test_gaps_emit_unknown_placeholder(self) -> None:
        # Subset training rebases ids contiguous, but a misconfigured
        # caller could pass a gappy mapping. Guard against blank lines.
        out = render_labels_file({0: 'pickup', 2: 'license_plate'})
        lines = out.splitlines()
        assert lines == ['pickup', 'unknown_1', 'license_plate']

    def test_empty_mapping(self) -> None:
        assert render_labels_file({}) == ''

    def test_trailing_newline(self) -> None:
        out = render_labels_file({0: 'pickup'})
        assert out.endswith('\n')


# =============================================================================
# Constants sanity
# =============================================================================


def test_defaults_are_sane() -> None:
    assert DEFAULT_INPUT_SIZE == 640
    assert DEFAULT_MAX_BATCH == 8
