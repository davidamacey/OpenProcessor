"""Size and head turn of a detected face, from the engine's box and five landmarks.

Both take what :func:`~src.services.engine_inference.face_result` gives (boxes and landmarks as
fractions of the oriented frame) and the frame's size in pixels, so a frame that is not square is
measured in pixels, not in fractions.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

#: How far the nose tip stands out of the plane of the eyes, in half eye spacings (a model constant,
#: not a measurement of one face). A turn of ``t`` moves the nose ``depth * sin(t)`` across the
#: picture while the half eye spacing shrinks to ``cos(t)``, so the nose offset over the half
#: spacing is ``depth * tan(t)``. 0.95 is the middle of the 0.9 to 1.0 the tests cover: within 3
#: degrees of the true turn up to 45 degrees for a nose 5 percent flatter or deeper.
NOSE_DEPTH = 0.95


def side_px(bbox_norm: Sequence[float], width: int, height: int) -> int:
    """The longer side of the face box in pixels of the oriented frame, rounded to a whole pixel."""
    x1, y1, x2, y2 = bbox_norm
    return round(max((x2 - x1) * width, (y2 - y1) * height))


def yaw_deg(landmarks_norm: Sequence[float], width: int, height: int) -> float:
    """The head's turn about the vertical axis in degrees, positive when the nose is to the right
    of the eye midpoint in the picture, negative to the left; 0 for a face looking at the camera.

    The landmarks are the five points SCRFD gives, as ``x, y`` pairs in this order: the eye on the
    picture's left, the eye on its right, the nose tip and the two mouth corners. With the eye
    centres ``le`` and ``re`` and the nose ``n`` in pixels, ``mid = (le + re) / 2``,
    ``half = |re - le| / 2`` and ``yaw = atan(((n.x - mid.x) / half) / NOSE_DEPTH)``: an
    orthographic model of the face, in which the nose offset from the eye midline grows with
    ``sin(yaw)`` while the eye spacing shrinks with ``cos(yaw)``, so the arc tangent, not the arc
    sine, recovers the angle. Eyes on one point give 0.
    """
    lx, ly, rx, ry, nx, _ny = (
        landmarks_norm[0] * width,
        landmarks_norm[1] * height,
        landmarks_norm[2] * width,
        landmarks_norm[3] * height,
        landmarks_norm[4] * width,
        landmarks_norm[5] * height,
    )
    half = math.hypot(rx - lx, ry - ly) / 2
    if half == 0:
        return 0.0
    offset = (nx - (lx + rx) / 2) / half
    return math.degrees(math.atan(offset / NOSE_DEPTH))
