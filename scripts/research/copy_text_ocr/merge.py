"""Arm E: the line merge (plan section 5.4), a pure function over served lines.

Two lines join when all hold: their directions differ by at most ``MAX_ANGLE`` degrees; they share at least half
of the shorter height measured along the normal; their heights are within a factor of ``MAX_HEIGHT_RATIO``; the
gap along the line direction is at most ``k`` heights (an overlap of up to half a height still joins, so two
detector boxes that touch merge). Joining is transitive. The text is the members in order along the direction,
one space apart; the polygon is the minimum-area rectangle of the union of the members' points; the score is the
mean weighted by characters.

The text direction is the box's long side when it is at least 1.5 times the short one, the same turn the product
gives a tall box before it reads it.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


MAX_ANGLE = 10.0
MIN_SHARE = 0.5
MAX_HEIGHT_RATIO = 1.5
TALL = 1.5
OVERLAP_ALLOWED = 0.5  # of a height; a negative gap this deep still joins


class _Geometry:
    __slots__ = ('angle', 'centre', 'direction', 'height', 'normal', 'width')

    def __init__(self, poly: list[list[float]]) -> None:
        p = np.asarray(poly[:4], dtype=float)
        top = float(np.linalg.norm(p[1] - p[0]))
        left = float(np.linalg.norm(p[3] - p[0]))
        wide = top * TALL > left
        vector = (p[1] - p[0]) if wide else (p[3] - p[0])
        angle = math.degrees(math.atan2(vector[1], vector[0]))
        if angle > 90:
            angle -= 180
        elif angle <= -90:
            angle += 180
        self.angle = angle
        rad = math.radians(angle)
        self.direction = np.array([math.cos(rad), math.sin(rad)])
        self.normal = np.array([-math.sin(rad), math.cos(rad)])
        self.centre = p.mean(axis=0)
        # extents of the polygon along the direction and along the normal
        along = p @ self.direction
        across = p @ self.normal
        self.width = float(along.max() - along.min())
        self.height = float(across.max() - across.min())


def _joins(a: _Geometry, b: _Geometry, k: float) -> bool:
    diff = abs(a.angle - b.angle)
    diff = min(diff, 180.0 - diff)
    if diff > MAX_ANGLE:
        return False
    low, high = sorted((a.height, b.height))
    if low <= 0 or high / low > MAX_HEIGHT_RATIO:
        return False
    direction = a.direction + b.direction
    norm = float(np.linalg.norm(direction))
    direction = a.direction if norm < 1e-9 else direction / norm
    normal = np.array([-direction[1], direction[0]])
    delta = b.centre - a.centre
    offset = float(delta @ normal)
    shared = min(a.height / 2, offset + b.height / 2) - max(-a.height / 2, offset - b.height / 2)
    if shared < MIN_SHARE * min(a.height, b.height):
        return False
    gap = abs(float(delta @ direction)) - (a.width + b.width) / 2
    height = (a.height + b.height) / 2
    return -OVERLAP_ALLOWED * height <= gap <= k * height


def _components(geoms: list[_Geometry], k: float) -> list[list[int]]:
    parent = list(range(len(geoms)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(geoms):
        for j in range(i + 1, len(geoms)):
            b = geoms[j]
            reach = (
                (a.width + b.width) / 2 + k * (a.height + b.height) / 2 + max(a.height, b.height)
            )
            if float(np.linalg.norm(a.centre - b.centre)) > reach:
                continue
            if _joins(a, b, k):
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(geoms)):
        groups.setdefault(root(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def merge_lines(
    lines: list[dict[str, Any]], k: float, width: int, height: int
) -> list[dict[str, Any]]:
    """Merge served lines (``text``, ``poly`` in pixels, ``score``) that sit on one text line; ``k`` in heights."""
    if len(lines) < 2:
        return list(lines)
    geoms = [_Geometry(line['poly']) for line in lines]
    out = []
    for members in _components(geoms, k):
        if len(members) == 1:
            out.append(lines[members[0]])
            continue
        mean_dir = np.mean([geoms[i].direction for i in members], axis=0)
        mean_dir = mean_dir / max(float(np.linalg.norm(mean_dir)), 1e-9)
        order = sorted(members, key=lambda i: float(geoms[i].centre @ mean_dir))
        text = ' '.join(lines[i]['text'] for i in order)
        points = np.concatenate(
            [np.asarray(lines[i]['poly'][:4], dtype=np.float32) for i in members]
        )
        rect = cv2.boxPoints(cv2.minAreaRect(points))
        poly = _clockwise_from_top_left(rect)
        score = _weighted_score([(lines[i]['text'], lines[i].get('score')) for i in order])
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        box = [
            min(1.0, max(0.0, min(xs) / width)),
            min(1.0, max(0.0, min(ys) / height)),
            min(1.0, max(0.0, max(xs) / width)),
            min(1.0, max(0.0, max(ys) / height)),
        ]
        out.append({'text': text, 'box': box, 'poly': poly, 'score': score})
    return out


def _weighted_score(parts: list[tuple[str, float | None]]) -> float | None:
    """The mean of the read scores weighted by characters; ``None`` when a member has no score."""
    total = weight = 0.0
    for text, value in parts:
        if value is None:
            return None
        total += max(1, len(text)) * value
        weight += max(1, len(text))
    return total / weight


def _clockwise_from_top_left(rect: np.ndarray) -> list[list[float]]:
    """Four corners as top-left, top-right, bottom-right, bottom-left in the image frame."""
    sums = rect.sum(axis=1)
    diffs = rect[:, 0] - rect[:, 1]
    tl, br = rect[int(np.argmin(sums))], rect[int(np.argmax(sums))]
    tr, bl = rect[int(np.argmax(diffs))], rect[int(np.argmin(diffs))]
    return [[float(v) for v in p] for p in (tl, tr, br, bl)]
