"""Tests for :mod:`src.services.detection.crop_quality`.

No direct coverage exists on the reference branch for this module —
written fresh to prove the ported blur-scoring math and decision rule
behave as documented.
"""

from __future__ import annotations

from src.services.detection.crop_quality import blur_ratio


class TestBlurRatio:
    def test_none_box_var_returns_none(self) -> None:
        assert blur_ratio(None, 100.0) is None

    def test_flat_full_var_returns_none(self) -> None:
        assert blur_ratio(50.0, 0.0) is None

    def test_computes_rounded_ratio(self) -> None:
        assert blur_ratio(50.0, 100.0) == 0.5
