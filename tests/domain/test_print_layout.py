"""Book layout: framing to any aspect, templates, the page programme (chapter 12, L-LO)."""

from __future__ import annotations

import random

import pytest

from src.domain.framing import FACE_MARGIN, PhotoSubject, frame_to_aspect, grow_face
from src.domain.memory_timeline import FULL_FRAME, Rect


_EPS = 1e-6


def _random_subject(rng: random.Random) -> PhotoSubject:
    width = rng.choice((6000, 4000, 3000, 2000))
    height = rng.choice((4000, 6000, 3000, 2500, 2000))
    faces = []
    for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
        side = rng.uniform(0.04, 0.35)
        x0, y0 = rng.uniform(0.0, 1 - side), rng.uniform(0.0, 1 - side)
        faces.append((x0, y0, x0 + side, y0 + side))
    return PhotoSubject(width, height, faces=tuple(faces))


def _inside(inner: Rect, outer: Rect, tol: float) -> bool:
    return (
        outer[0] - tol <= inner[0]
        and outer[1] - tol <= inner[1]
        and inner[2] <= outer[2] + tol
        and inner[3] <= outer[3] + tol
    )


def _grown_union(subject: PhotoSubject) -> Rect | None:
    if not subject.faces:
        return None
    grown = [grow_face(f) for f in subject.faces]
    return (
        min(g[0] for g in grown),
        min(g[1] for g in grown),
        max(g[2] for g in grown),
        max(g[3] for g in grown),
    )


def _can_hold(subject: PhotoSubject, aspect: float, keep: Rect) -> bool:
    """Brute force: try every origin that an inequality of the problem can make extreme."""
    face = _grown_union(subject)
    pa = subject.aspect
    cw, ch = (1.0, pa / aspect) if aspect >= pa else (aspect / pa, 1.0)
    if face is None:
        return True

    def axis(size: float, f0: float, f1: float, k0: float, k1: float) -> bool:
        room = FACE_MARGIN * size
        need0, need1 = max(f0 - room, 0.0), min(f1 + room, 1.0)
        candidates = (0.0, 1.0 - size, need0 - k0 * size, need1 - k1 * size)
        for o in candidates:
            if o < -_EPS or o + size > 1.0 + _EPS:
                continue
            if o + k0 * size <= need0 + _EPS and need1 <= o + k1 * size + _EPS:
                return True
        return False

    return axis(cw, face[0], face[2], keep[0], keep[2]) and axis(
        ch, face[1], face[3], keep[1], keep[3]
    )


def test_frame_to_aspect_has_the_crop_of_the_aspect_and_holds_every_grown_face() -> None:
    rng = random.Random(12)
    for _ in range(1000):
        subject = _random_subject(rng)
        aspect = rng.uniform(0.5, 2.0)
        crop = frame_to_aspect(subject, aspect)
        if crop is None:
            assert not _can_hold(subject, aspect, FULL_FRAME)
            continue
        w, h = crop[2] - crop[0], crop[3] - crop[1]
        assert w / h * subject.aspect == pytest.approx(aspect, rel=1e-4)
        assert _inside(crop, FULL_FRAME, _EPS)
        face = _grown_union(subject)
        if face is not None:
            assert crop[0] <= face[0] + _EPS
            assert crop[1] <= face[1] + _EPS
            assert face[2] <= crop[2] + _EPS
            assert face[3] <= crop[3] + _EPS


def test_frame_to_aspect_answers_none_exactly_when_no_origin_can_hold_the_faces() -> None:
    rng = random.Random(7)
    nones = 0
    for _ in range(1500):
        subject = _random_subject(rng)
        aspect = rng.uniform(0.5, 2.0)
        keep = (
            rng.uniform(0, 0.15),
            rng.uniform(0, 0.15),
            rng.uniform(0.85, 1),
            rng.uniform(0.85, 1),
        )
        crop = frame_to_aspect(subject, aspect, keep=keep)
        assert (crop is not None) == _can_hold(subject, aspect, keep)
        nones += crop is None
    assert nones > 50


def test_frame_to_aspect_keeps_faces_inside_the_keep_part_of_the_crop() -> None:
    rng = random.Random(3)
    checked = 0
    for _ in range(1000):
        subject = _random_subject(rng)
        aspect = rng.uniform(0.5, 2.0)
        keep = (0.04, 0.04, 0.96, 0.96)
        crop = frame_to_aspect(subject, aspect, keep=keep)
        face = _grown_union(subject)
        if crop is None or face is None:
            continue
        checked += 1
        w, h = crop[2] - crop[0], crop[3] - crop[1]
        assert crop[0] + keep[0] * w <= face[0] + _EPS
        assert face[2] <= crop[0] + keep[2] * w + _EPS
        assert crop[1] + keep[1] * h <= face[1] + _EPS
        assert face[3] <= crop[1] + keep[3] * h + _EPS
    assert checked > 100


def test_a_face_on_the_photos_edge_cannot_sit_inside_a_keep_that_is_inside_the_crop() -> None:
    subject = PhotoSubject(4000, 3000, faces=((0.0, 0.4, 0.1, 0.6),))
    assert frame_to_aspect(subject, 4 / 3) is not None
    assert frame_to_aspect(subject, 4 / 3, keep=(0.05, 0.0, 1.0, 1.0)) is None
