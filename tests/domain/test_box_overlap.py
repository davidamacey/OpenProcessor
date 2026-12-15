"""``box_overlap.iou`` is the one overlap rule; this table is every degenerate case the former copies answered."""

from __future__ import annotations

import math

import pytest

from src.domain.box_overlap import iou


NAN = math.nan

CASES = [
    ('identical', (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), 1.0),
    ('disjoint', (0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0), 0.0),
    ('touching edges', (0.0, 0.0, 10.0, 10.0), (10.0, 0.0, 20.0, 10.0), 0.0),
    ('half overlap', (0.0, 0.0, 0.5, 1.0), (0.25, 0.0, 0.75, 1.0), 1 / 3),
    ('corner overlap', (0.0, 0.0, 10.0, 10.0), (5.0, 5.0, 15.0, 15.0), 25.0 / 175.0),
    ('contained', (0.0, 0.0, 1.0, 1.0), (0.25, 0.25, 0.75, 0.75), 0.25),
    ('zero area first', (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 10.0, 10.0), 0.0),
    ('both zero area', (0.5, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5), 0.0),
    ('inverted x', (0.8, 0.0, 0.2, 1.0), (0.0, 0.0, 1.0, 1.0), 0.0),
    ('inverted y', (0.0, 0.8, 1.0, 0.2), (0.0, 0.0, 1.0, 1.0), 0.0),
    ('both inverted', (0.8, 0.8, 0.2, 0.2), (0.8, 0.8, 0.2, 0.2), 0.0),
    ('nan coordinate', (NAN, 0.0, 0.5, 1.0), (0.0, 0.0, 1.0, 1.0), 0.0),
]


@pytest.mark.parametrize(('a', 'b', 'expected'), [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_the_overlap_of_two_boxes(
    a: tuple[float, ...], b: tuple[float, ...], expected: float
) -> None:
    assert iou(a, b) == pytest.approx(expected)
    assert iou(b, a) == pytest.approx(expected)
