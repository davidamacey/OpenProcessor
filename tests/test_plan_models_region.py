"""``plan_models`` names every Triton model a plan calls, the region detector included.

The on-demand load (``OP_TRITON_ON_DEMAND``) loads exactly what ``plan_models`` returns, so a model it
leaves out is never loaded by a pass and the engine call fails on a model that is not resident (plate
reading plan, section 2.8).
"""

from __future__ import annotations

from src.domain import frame_engine_wire as wire
from src.services import engine_inference


def _region_plan(model: str = 'identity_text_detector') -> wire.EnginePlan:
    spec = wire.RegionDetectorSpec(
        model=model, input_size=640, letterbox_fill=114, confidence_floor=0.5, output='fused'
    )
    return wire.EnginePlan(branches=('region',), region_detector=spec)


def test_a_region_plan_names_its_detector() -> None:
    assert engine_inference.plan_models(_region_plan()) == ('identity_text_detector',)


def test_a_plan_with_a_region_and_other_branches_lists_each_model_once() -> None:
    plan = _region_plan('yolov11_small_trt_end2end')
    plan = wire.EnginePlan(
        branches=('region', 'detect'),
        region_detector=plan.region_detector,
        detector=wire.DetectorSpec('yolov11_small_trt_end2end', 640, 114),
    )
    assert engine_inference.plan_models(plan) == ('yolov11_small_trt_end2end',)
