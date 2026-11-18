"""Behavior pins for the one fused detector contract: the shape test and the row parser."""

from __future__ import annotations

import numpy as np
import pytest

from src.clients.model_adapters import FusedDetAdapter, is_fused_shape


pytestmark = pytest.mark.integration


class _Response:
    """Duck-typed Triton response backed by a dict of arrays."""

    def __init__(self, tensors: dict[str, np.ndarray]):
        self._tensors = tensors

    def as_numpy(self, name: str) -> np.ndarray:
        return self._tensors[name]


@pytest.mark.parametrize('shape', [[-1, 300, 6], [300, 6]])
def test_the_fused_shape_is_accepted_with_and_without_batch_axis(shape: list[int]) -> None:
    assert is_fused_shape(shape)


@pytest.mark.parametrize('shape', [[-1, 100, 6], [-1, 5, 8400], [-1, 300, 7], [6], [512]])
def test_a_shape_that_is_not_300_by_6_is_refused(shape: list[int]) -> None:
    assert not is_fused_shape(shape)


def test_fused_parse_drops_zero_score_padding() -> None:
    rows = np.zeros((2, 300, 6), dtype=np.float32)
    rows[0, 0] = [10, 20, 110, 220, 0.9, 3]
    rows[0, 1] = [5, 5, 50, 50, 0.4, 1]
    rows[1, 0] = [1, 2, 3, 4, 0.7, 0]

    results = FusedDetAdapter('output0').parse(_Response({'output0': rows}), 2)

    assert results[0]['num_dets'] == 2
    assert results[1]['num_dets'] == 1
    assert set(results[0]) == {'num_dets', 'boxes', 'scores', 'classes', 'box_frame'}
    assert results[0]['classes'].dtype == np.int32
    assert results[0]['boxes'].shape == (2, 4)
    assert pytest.approx(results[0]['scores'][0], abs=1e-6) == 0.9
