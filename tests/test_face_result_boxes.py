"""The face boxes ``face_result`` serves are inside the frame: a thumbnail cut needs
``0 <= x1 < x2 <= 1`` and the detector's boxes may run past the edge."""

from __future__ import annotations

import numpy as np
import pytest

from src.clients import frame_engine
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services import engine_inference


W, H = 800, 400


def _engine(boxes: list[list[float]]) -> engine_inference.Engine:
    n = len(boxes)
    outputs = {
        engine_out.FACE_BOXES: np.array(boxes, np.float32).reshape(n, 4),
        engine_out.FACE_LANDMARKS: np.full((n, 10), 100.0, np.float32),
        engine_out.FACE_SCORES: np.linspace(0.9, 0.5, n, dtype=np.float32),
        engine_out.FACE_BLUR_SUMS: np.zeros((n, 3), np.int64),
        engine_out.FACE_EMBEDDINGS: np.eye(n, 512, dtype=np.float32),
        engine_out.FACE_EMBEDDED: np.ones(n, np.bool_),
    }
    answer = frame_engine.EngineAnswer(wire.STATUS_OK, 'test', {}, outputs)
    return engine_inference.Engine(answer, W, H)


def test_a_box_past_the_frame_edge_is_cut_to_the_frame() -> None:
    got = engine_inference.face_result(_engine([[744.93, 107.2, 810.4, 164.4]]), embedded=True)
    x1, y1, x2, y2 = got['face_boxes'][0]
    assert (x1, y1) == pytest.approx((744.93 / W, 107.2 / H), abs=1e-6)
    assert x2 == 1.0
    assert y2 == pytest.approx(164.4 / H, abs=1e-6)


def test_a_face_wholly_outside_the_frame_is_dropped_with_its_row_in_every_list() -> None:
    got = engine_inference.face_result(
        _engine([[10.0, 10.0, 90.0, 90.0], [820.0, 10.0, 900.0, 90.0], [20.0, 20.0, 60.0, 80.0]]),
        embedded=True,
    )
    assert got['num_faces'] == 2
    assert len(got['face_boxes']) == len(got['face_scores']) == len(got['face_landmarks']) == 2
    assert (
        len(got['face_embeddings']) == len(got['face_quality']) == len(got['face_sharpness']) == 2
    )
    assert got['face_scores'] == pytest.approx([0.9, 0.5])
    assert got['face_embeddings'][1][2] == 1.0


def test_the_last_rows_of_a_plan_with_regions_are_named_as_its_template_faces() -> None:
    boxes = [[10.0, 10.0, 90.0, 90.0], [820.0, 10.0, 900.0, 90.0], [100.0, 100.0, 200.0, 200.0]]
    boxes += [[300.0, 100.0, 400.0, 200.0], [500.0, 100.0, 600.0, 200.0]]
    got = engine_inference.face_result(_engine(boxes), embedded=True, regions=2)
    assert got['face_regions'] == [-1, -1, 0, 1], 'the face outside the frame drops its row'
    plain = engine_inference.face_result(_engine(boxes), embedded=True)
    assert plain['face_regions'] == [-1, -1, -1, -1]
