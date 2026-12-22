"""The pose model in the engine plan: its spec, its on-demand load and the models a plan calls.

``OP_POSE_MODEL`` (``ServedModels.POSE_MODEL``) is no part of the preload, so the plan that names it
must list it in :func:`engine_inference.plan_models` (the photo path loads those before the call, and
``call_reloading`` covers an idle unload) and its spec comes from the model's served config like a
detector's.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest

from src.config.settings import ServedModels
from src.domain import frame_engine_wire as wire
from src.domain.suppression import TOPK_DEFAULT_CONF, SuppressionSettings
from src.services import engine_inference
from src.services.models import model_control


POSE = ServedModels.POSE_MODEL


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """The engine answers ``served['config']`` for any model and records each load it is asked for."""
    state: dict[str, Any] = {
        'config': {
            'max_batch_size': 8,
            'input': [{'name': 'images', 'data_type': 'TYPE_UINT8', 'dims': ['3', '320', '320']}],
        },
        'loaded': [],
    }

    async def config(_self: object, _name: str) -> dict[str, Any]:
        answer: dict[str, Any] = state['config']
        return answer

    async def ensure_loaded(name: str, **_kw: object) -> bool:
        state['loaded'].append(name)
        return True

    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', config)
    monkeypatch.setattr(engine_inference, 'ensure_loaded', ensure_loaded)
    engine_inference._served.clear()
    yield state
    engine_inference._served.clear()


def test_the_pose_spec_names_the_model_and_the_input_size_it_serves(served: dict[str, Any]) -> None:
    spec = asyncio.run(engine_inference.pose_spec())
    floor = SuppressionSettings(conf=TOPK_DEFAULT_CONF)
    assert spec == wire.PoseSpec(POSE, 320, engine_inference.DETECTOR_FILL, floor)
    assert served['loaded'] == [POSE], 'the model is loaded before its config is read'


def test_the_pose_spec_asks_the_engine_for_the_suppression_it_is_given(
    served: dict[str, Any],
) -> None:
    ask = SuppressionSettings(conf=0.4)
    assert asyncio.run(engine_inference.pose_spec(ask)).suppression == ask


def test_a_plan_with_pose_names_the_pose_model_once_beside_the_other_models() -> None:
    detector = wire.DetectorSpec('yolo26_small_trt', 640, 114)
    plan = wire.EnginePlan(
        branches=('detect', 'pose'), detector=detector, pose=wire.PoseSpec(POSE, 640, 114)
    )
    assert engine_inference.plan_models(plan) == ('yolo26_small_trt', POSE)


def test_the_engine_plan_carries_the_pose_spec_and_refuses_a_pose_branch_without_one() -> None:
    spec = wire.PoseSpec(POSE, 640, 114)
    plan = engine_inference.engine_plan(['pose'], pose=spec)
    assert plan.branches == ('pose',)
    assert plan.pose == spec
    with pytest.raises(ValueError, match='pose'):
        engine_inference.engine_plan(['pose'])


def test_a_plan_without_the_pose_branch_carries_no_pose_spec() -> None:
    detector = wire.DetectorSpec('yolo26_small_trt', 640, 114)
    plan = engine_inference.engine_plan(['detect'], detector=detector)
    assert plan.pose is None


def test_the_crop_branch_is_met_by_pose_alone_and_refused_with_neither_box_source() -> None:
    plan = engine_inference.engine_plan(['pose', 'embed_crops'], pose=wire.PoseSpec(POSE, 640, 114))
    assert plan.branches == ('pose', 'embed_crops')
    assert plan.crop_embed is not None
    with pytest.raises(ValueError, match='embed_crops needs detect'):
        engine_inference.engine_plan(['embed_crops'])
    assert engine_inference.engine_plan(['embed_crops'], has_boxes=True).branches == (
        'embed_crops',
    )
