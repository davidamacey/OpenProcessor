"""The ``expressions`` branch on the frame engine's plan (plan 17 section 3.2): its settings, its
two modes (the ``faces`` branch's faces, or the plan's ``given`` stored faces) and the refusals."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire


FACES = {'detector': 'scrfd_u8', 'input_size': 640, 'recogniser': 'arcface_u8', 'batch': 32,
         'score_min': 0.5, 'nms': 0.4, 'max_faces': 128}  # fmt: skip
MODELS = {'landmarker': 'facemesh_v2', 'blendshapes': 'blendshape_v2'}
FACE = {
    'box': [100, 120, 300, 330],
    'landmarks': [150, 180, 250, 180, 200, 230, 160, 280, 240, 280],
}


def _text(branches: list[str], **over: Any) -> str:
    body: dict[str, Any] = {'version': 1, 'branches': branches, 'crops': 'none', **over}
    return json.dumps(body)


def _fault(text: str) -> tuple[str, str]:
    with pytest.raises(wire.EnginePlanError) as caught:
        wire.parse_plan(text, has_boxes=False)
    return caught.value.fault, caught.value.detail


def test_ingest_mode_runs_after_the_faces_with_the_defaults() -> None:
    plan = wire.parse_plan(
        _text(['faces', 'expressions'], faces=FACES, expressions=MODELS), has_boxes=False
    )
    assert plan.expressions == wire.ExpressionSpec(
        landmarker='facemesh_v2', blendshapes='blendshape_v2', batch=16, min_side_px=64
    )
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert wire.expected_outputs(plan)[-2:] == (
        engine_out.FACE_EXPRESSIONS,
        engine_out.FACE_EXPRESSED,
    )
    assert engine_out.OUTPUT_DATATYPES[engine_out.FACE_EXPRESSIONS] == 'FP32'
    assert engine_out.OUTPUT_DATATYPES[engine_out.FACE_EXPRESSED] == 'BOOL'
    assert engine_out.FACE_EXPRESSION_COLUMNS == ('eyes_closed', 'smile')


def test_given_mode_judges_stored_faces_with_no_faces_branch() -> None:
    drawn = {'box': [400, 100, 480, 190]}
    plan = wire.parse_plan(
        _text(['expressions'], expressions={**MODELS, 'given': [FACE, drawn]}), has_boxes=False
    )
    assert plan.expressions is not None
    given = plan.expressions.given
    assert given is not None
    assert given[0].landmarks == tuple(float(v) for v in FACE['landmarks'])
    assert given[1] == wire.GivenFace(box=(400.0, 100.0, 480.0, 190.0), landmarks=None)
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_expressions_without_faces_in_ingest_mode_is_a_missing_dependency() -> None:
    assert _fault(_text(['expressions'], expressions=MODELS)) == ('missing_dependency', 'faces')


def test_given_faces_beside_the_faces_branch_are_refused() -> None:
    text = _text(['faces', 'expressions'], faces=FACES, expressions={**MODELS, 'given': [FACE]})
    assert _fault(text) == ('bad_field', 'expressions.given')


@pytest.mark.parametrize(
    'given',
    [
        FACE,
        [{'box': [300, 120, 100, 330]}],
        [{'box': [100, 120, 300]}],
        [{'box': [-1, 120, 300, 330]}],
        [{'landmarks': FACE['landmarks']}],
        [{**FACE, 'landmarks': FACE['landmarks'][:8]}],
        [{**FACE, 'landmarks': None}],
        [{**FACE, 'landmarks': [True, *FACE['landmarks'][1:]]}],
        [{**FACE, 'score': 0.9}],
        [{'box': [1, 1, 2, 2]}] * (wire.MAX_GIVEN_FACES + 1),
    ],
)
def test_a_malformed_given_face_refuses_the_plan(given: object) -> None:
    text = _text(['expressions'], expressions={**MODELS, 'given': given})
    assert _fault(text) == ('bad_field', 'expressions.given')


def test_the_settings_come_with_the_branch_and_only_with_it() -> None:
    assert _fault(_text(['faces', 'expressions'], faces=FACES)) == ('missing_field', 'expressions')
    assert _fault(_text(['faces'], faces=FACES, expressions=MODELS)) == ('bad_field', 'expressions')
    assert _fault(
        _text(['faces', 'expressions'], faces=FACES, expressions={**MODELS, 'batch': 0})
    ) == ('bad_field', 'expressions.batch')
