"""scripts/research/photo_quality/focus_qd0.py: the truth classes of step QD0 (plan 17 section 6) on hand-built rows.

What is checked: a photo whose main faces are heavily blurred while a smaller face is clear is a positive, sharp
main faces and blur everywhere are the two negatives, occluded or invalid faces are not counted, a photo with no
main face of 64 px is left out, and sizes are read on the 1,024 pixel picture.
"""

from __future__ import annotations

import numpy as np

from scripts.research.photo_quality import focus_qd0 as qd


def _face(side: float, blur: int, *, occluded: int = 0, invalid: int = 0) -> list[float]:
    return [0.0, 0.0, side, side, blur, 0, 0, invalid, occluded, 0]


def test_soft_main_faces_beside_a_clear_small_face_are_a_positive() -> None:
    faces = np.array([_face(200, 2), _face(150, 2), _face(40, 0)])
    assert qd.classify(faces, 1.0) == 'positive'
    # the clear face is under 32 px on the 1,024 picture
    assert qd.classify(np.array([_face(200, 2), _face(30, 0)]), 1.0) is None


def test_the_two_negatives_and_what_is_not_counted() -> None:
    assert qd.classify(np.array([_face(200, 0), _face(150, 0), _face(40, 2)]), 1.0) == 'sharp_faces'
    assert qd.classify(np.array([_face(200, 2), _face(40, 2)]), 1.0) == 'soft_everywhere'
    # an occluded clear face is not counted as the sharp other face
    assert qd.classify(np.array([_face(200, 2), _face(40, 0, occluded=1)]), 1.0) is None
    assert qd.classify(np.array([_face(200, 0, invalid=1)]), 1.0) is None


def test_main_faces_are_64_px_on_the_1024_picture() -> None:
    faces = np.array([_face(100, 0)])
    assert qd.classify(faces, 1.0) == 'sharp_faces'
    assert qd.classify(faces, 0.5) is None
