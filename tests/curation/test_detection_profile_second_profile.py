"""Proof that the detection cascade is actually generic, not just renamed.

Builds a SECOND, non-plate ``DetectionProfile`` (a hypothetical 'box'
region type with a tighter, more square-ish aspect band than the
license-plate default) and drives it through the same cascade
primitives that ``REFERENCE_LICENSE_PLATE_PROFILE`` uses. If a heuristic were still
hardcoded to the license-plate constants, this profile's tighter aspect
band would have no effect and this test would fail to demonstrate a
behavioral difference.

Per ``docs/design/curation_design_rationale.md`` §2.3, this is the real
proof the genericization happened rather than a rename.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _region_profile_fixture import EXAMPLE_LICENSE_PLATE_PROFILE as REFERENCE_LICENSE_PLATE_PROFILE

from src.config import DetectionProfile
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.cascade_detect.ocr_recognizer import OcrRegion
from src.services.detection.cascade_detect.region_detector import RegionDetector


BOX_PROFILE = DetectionProfile(
    name='box',
    detector_model='box_detector_v1',
    detector_version='2',
    input_size=512,
    confidence_floor=0.6,
    batch_limit=8,
    letterbox_fill=(0, 0, 0),
    text_hint_aspect_min=0.8,
    text_hint_aspect_max=1.2,
    text_hint_rec_floor=0.9,
    text_hint_len_min=2,
    text_hint_len_max=6,
)


class _FakeInferResult:
    def __init__(self, output: np.ndarray) -> None:
        self._output = output

    def as_numpy(self, name: str) -> np.ndarray:
        return self._output


def test_profiles_are_distinct_instances() -> None:
    """Sanity: the two profiles really do carry different values."""
    assert BOX_PROFILE.name != REFERENCE_LICENSE_PLATE_PROFILE.name
    assert BOX_PROFILE.detector_model != REFERENCE_LICENSE_PLATE_PROFILE.detector_model
    assert BOX_PROFILE.text_hint_aspect_min != REFERENCE_LICENSE_PLATE_PROFILE.text_hint_aspect_min
    assert BOX_PROFILE.confidence_floor != REFERENCE_LICENSE_PLATE_PROFILE.confidence_floor
    assert BOX_PROFILE.input_size != REFERENCE_LICENSE_PLATE_PROFILE.input_size


@pytest.mark.asyncio
async def test_region_detector_plan_carries_the_profile_model_size_fill_and_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``RegionDetector`` sources its model, input size, fill and floor from the profile, and
    stamps its candidates with the profile's own model name."""
    import src.services.detection.cascade_detect.region_detector as module
    from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire

    seen: list[wire.EnginePlan] = []

    async def engine(
        _pool: Any, _photo: Any, plan: wire.EnginePlan, _boxes: Any, **_kw: Any
    ) -> Any:
        seen.append(plan)
        outputs = {
            engine_out.REGION_BOXES: np.array([[0.4, 0.4, 0.6, 0.6]], np.float64),
            engine_out.REGION_SCORES: np.array([0.65], np.float64),
            engine_out.REGION_CLASSES: np.zeros(1, np.int32),
            engine_out.REGION_COUNTS: np.array([1], np.int32),
        }
        return type('Answer', (), {'outputs': outputs})()

    monkeypatch.setattr(module, 'call_engine', engine)
    monkeypatch.setattr('src.app.resources.get_frame_engine_pool', lambda: object())
    detector = RegionDetector(BOX_PROFILE)
    assert detector.model_name == 'box_detector_v1'
    assert detector.confidence_floor == pytest.approx(0.6)

    [[result]] = await detector.detect_batch_multi(b'photo', [(0.0, 0.0, 1.0, 1.0)])
    assert isinstance(result, RegionCandidate)
    assert result.source == 'box_detector_v1'
    spec = seen[0].region_detector
    assert spec is not None
    assert (spec.model, spec.input_size) == ('box_detector_v1', BOX_PROFILE.input_size)
    assert spec.letterbox_fill == BOX_PROFILE.letterbox_fill[0]
    assert spec.confidence_floor == pytest.approx(0.6)


def test_ocr_region_text_candidate_gate_is_profile_scoped() -> None:
    """The stricter text-hint promotion gate also reads the bound profile."""
    region = OcrRegion(
        bbox_norm=(0.1, 0.1, 0.3, 0.3),  # aspect 1.0 — inside box's 0.8-1.2 band
        text='A1',  # length 2 — clears box's text_hint_len_min=2
        text_raw='A1',
        det_score=0.95,
        rec_score=0.95,
        profile=BOX_PROFILE,
    )
    assert region.is_region_text_candidate

    # Same bbox + text bound to the reference detector's default profile fails on both
    # counts: aspect 1.0 is outside the default's 1.5-7.0 band, and
    # length 2 is below the default's text_hint_len_min=4. Proves the
    # gate reads the bound profile rather than a module constant.
    default_equivalent = OcrRegion(
        bbox_norm=region.bbox_norm,
        text=region.text,
        text_raw=region.text_raw,
        det_score=region.det_score,
        rec_score=region.rec_score,
        profile=REFERENCE_LICENSE_PLATE_PROFILE,
    )
    assert not default_equivalent.is_region_text_candidate
