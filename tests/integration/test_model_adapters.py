"""Behavior pins for the one fused detector contract: the shape test."""

from __future__ import annotations

import pytest

from src.clients.model_adapters import is_fused_shape


pytestmark = pytest.mark.integration


@pytest.mark.parametrize('shape', [[-1, 300, 6], [300, 6]])
def test_the_fused_shape_is_accepted_with_and_without_batch_axis(shape: list[int]) -> None:
    assert is_fused_shape(shape)


@pytest.mark.parametrize('shape', [[-1, 100, 6], [-1, 5, 8400], [-1, 300, 7], [6], [512]])
def test_a_shape_that_is_not_300_by_6_is_refused(shape: list[int]) -> None:
    assert not is_fused_shape(shape)
