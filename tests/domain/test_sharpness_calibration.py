"""The constants that read ``photo_signals.sharpness`` are calibrated to the 1024 px scale together.

``docs/research/sharpness_thresholds.md`` holds the evidence: the library's blur limit, the span above
it that counts as fully sharp and the print layout's neutral quality were fitted so that the shares of
real photos they flag are the ones the 2048 px constants (30, 4 x 30 = 120, 0.5) flagged. Changing one
without the others, or without that note, breaks the relation these tests pin.
"""

from __future__ import annotations

from src.domain.memory_scoring import SHARP_SPAN, UNMEASURED, UNSET_BLUR_LIMIT, sharpness_quality
from src.domain.print_layout import NEUTRAL_SHARPNESS
from src.domain.quality_signals import DEFAULT_BLUR_MAX, LONG_EDGE
from src.schemas.curation.culling_profile import CullingThresholds


def test_the_constants_are_calibrated_for_the_scale_they_read() -> None:
    assert LONG_EDGE == 1024
    assert DEFAULT_BLUR_MAX == 60.0
    assert SHARP_SPAN * DEFAULT_BLUR_MAX == 240.0


def test_one_blur_limit_serves_the_profile_and_the_memory_score() -> None:
    assert CullingThresholds().blur_max == DEFAULT_BLUR_MAX
    assert UNSET_BLUR_LIMIT == DEFAULT_BLUR_MAX


def test_a_photo_never_measured_is_neither_blamed_nor_praised_in_a_print() -> None:
    assert NEUTRAL_SHARPNESS == UNMEASURED == 0.5
    assert sharpness_quality(None, None, None) == NEUTRAL_SHARPNESS


def test_the_default_limit_puts_full_marks_at_the_calibrated_sharpness() -> None:
    assert sharpness_quality(240.0, None, 0.0) == 1.0
    assert sharpness_quality(120.0, None, 0.0) == NEUTRAL_SHARPNESS
