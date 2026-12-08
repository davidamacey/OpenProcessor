"""Face size and yaw from the engine's box and five landmarks, on landmarks made from a known pose."""

from __future__ import annotations

import math

import pytest

from src.domain.face_geometry import side_px, yaw_deg


# A five-point face in its own units, looking at the camera: left eye, right eye (image order), nose,
# left and right mouth corner, as (x, y, z) with z toward the camera. The nose tip stands out from
# the eye plane by ``depth`` times the half eye spacing.
def _template(depth: float) -> list[tuple[float, float, float]]:
    return [
        (-1.0, -1.0, 0.0),
        (1.0, -1.0, 0.0),
        (0.0, 0.2, depth),
        (-0.7, 1.2, 0.1),
        (0.7, 1.2, 0.1),
    ]


def _project(yaw: float, depth: float, width: int, height: int, scale: float = 40.0) -> list[float]:
    """Turn the template by ``yaw`` degrees about the vertical axis (positive moves the nose to the
    image right), project it straight onto the image and normalise by the frame."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    flat: list[float] = []
    for x, y, z in _template(depth):
        flat += [(width / 2 + scale * (x * c + z * s)) / width, (height / 2 + scale * y) / height]
    return flat


@pytest.mark.parametrize('yaw', [-45, -30, -15, 0, 15, 30, 45])
@pytest.mark.parametrize('depth', [0.9, 1.0])
@pytest.mark.parametrize(('width', 'height'), [(4000, 3000), (1080, 1920)])
def test_yaw_matches_the_pose_the_landmarks_were_made_from(
    yaw: int, depth: float, width: int, height: int
) -> None:
    got = yaw_deg(_project(yaw, depth, width, height), width, height)
    assert got == pytest.approx(yaw, abs=3)


def test_a_nose_right_of_the_eye_midpoint_is_positive() -> None:
    assert yaw_deg(_project(20, 1.0, 1000, 1000), 1000, 1000) > 0
    assert yaw_deg(_project(-20, 1.0, 1000, 1000), 1000, 1000) < 0


def test_eyes_on_one_point_give_zero_not_a_division_by_zero() -> None:
    assert yaw_deg([0.5, 0.5, 0.5, 0.5, 0.6, 0.6, 0.4, 0.7, 0.6, 0.7], 100, 100) == 0.0


def test_side_is_the_longest_side_in_pixels_of_the_frame() -> None:
    # 0.1 of 4000 wide is 400 px; 0.2 of 3000 high is 600 px
    assert side_px([0.30, 0.10, 0.40, 0.30], 4000, 3000) == 600
    assert side_px([0.30, 0.10, 0.60, 0.15], 4000, 3000) == 1200


def test_side_rounds_to_a_whole_pixel() -> None:
    assert side_px([0.0, 0.0, 0.0125, 0.0001], 100, 100) == 1
