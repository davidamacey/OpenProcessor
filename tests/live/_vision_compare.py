"""How two answers about one input are held against each other (the bars of plan 38, section E3).

Plain Python, so that ``tests/test_vision_live_helpers.py`` proves offline that each check fails on a
fault. The card tests that use it are ``tests/live/test_vision_route_parity.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


#: Boxes, points and scores of one network over the same pixels (E3).
WITHIN = 1e-4
#: The quality of a face, a formula over its box (E3).
QUALITY_WITHIN = 1e-5
#: Two vectors of the same input (E3; the product's own parity bar).
SAME_INPUT_COSINE = 0.9999
#: Two vectors of one object whose crop was cut twice: a box that went through a float32 may move a crop edge by a
#: pixel. The bar of the existing crop parity (``COS_MIN`` of ``tests/gpu/test_gpu_crop_encoder.py``).
RECUT_COSINE = 0.998


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError(f'vectors of {len(a)} and {len(b)} values are not of one space')
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0.0:
        raise ValueError('a vector of zeros')
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm


def assert_near(
    what: str, got: Sequence[float], want: Sequence[float], within: float = WITHIN
) -> None:
    assert len(got) == len(want), f'{what}: {len(got)} values against {len(want)}'
    for at, (g, w) in enumerate(zip(got, want, strict=True)):
        assert abs(g - w) <= within, f'{what} [{at}]: {g} against {w}'


def assert_same_vector(
    what: str, got: Sequence[float], want: Sequence[float], floor: float = SAME_INPUT_COSINE
) -> None:
    measured = cosine(got, want)
    assert measured >= floor, f'{what}: cosine {measured:.6f} under {floor}'


def order_errors(
    got: Sequence[Sequence[float]], want: Sequence[Sequence[float]], floor: float = RECUT_COSINE
) -> list[str]:
    """What is wrong with ``got`` as the vectors of the boxes ``want`` was made for, in order: each vector
    is close to its own box's and nearer to no other box's, so an order that moved by one fails."""
    if len(got) != len(want):
        return [f'{len(got)} vectors for {len(want)} boxes']
    errors = []
    for at, vector in enumerate(got):
        near = [cosine(vector, other) for other in want]
        best = max(range(len(near)), key=near.__getitem__)
        if near[at] < floor:
            errors.append(f'vector {at}: cosine {near[at]:.6f} with its own box, under {floor}')
        if near[best] > near[at] + 1e-6:
            errors.append(f'vector {at} is nearer to box {best} than to its own')
    return errors
