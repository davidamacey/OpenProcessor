"""#259: the PE vector is computed from the box that is stored.

Ingest used to cut the unclamped detector box (Pillow zero-pads past the frame) while the stored
``bbox_norm`` is clamped to the image; the vector then described pixels the stored box does not
contain. The engine cuts the image-clamped rectangle; interior boxes are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.domain.image_geometry import crop_rect


pytestmark = pytest.mark.usefixtures('offline_photos')


W, H = 100, 80
#: The rectangles the GPU engine cut, recorded (engine/crates/frame_engine/tests/golden/geometry.json).
ENGINE_RECTS = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / 'engine/crates/frame_engine/tests/golden/geometry.json'
    ).read_text()
)['crop_rect']
EDGE_BOXES = [
    (-5.4, -3.2, 30.0, 40.0),  # left and top
    (60.0, 20.0, 112.6, 90.3),  # right and bottom
    (-1.0, -1.0, 150.0, 120.0),  # all four sides
]
INTERIOR_BOXES = [(10.4, 5.5, 50.6, 60.49), (0.0, 0.0, 100.0, 80.0), (33.3, 33.3, 33.4, 33.4)]


def test_a_box_wholly_outside_the_frame_keeps_one_pixel_inside() -> None:
    assert crop_rect((120.0, 90.0, 130.0, 95.0), W, H) == (99, 79, 100, 80)


def test_the_cpu_rectangle_is_every_rectangle_the_engine_cut() -> None:
    assert len(ENGINE_RECTS) >= 900
    for case in ENGINE_RECTS:
        assert list(crop_rect(tuple(case['box']), case['w'], case['h'])) == case['out'], case
