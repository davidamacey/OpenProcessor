"""The poster of a video is never a dark or near-uniform frame (w26 gate: 11 of 379 posters had a mean luma
under 16). Synthetic timelines through ``_keep``, the rule that chooses the poster candidate."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.services.library.video.analyse_stills import StillAnalysis, frame_quality
from src.services.library.video.analyse_window import Carry, EngineStill, _keep


if TYPE_CHECKING:
    from collections.abc import Sequence


def _still(t_s: float, sharpness: float, exposure: float, black: float = 0.0) -> EngineStill:
    analysis = StillAnalysis([0.0], frame_quality(sharpness, exposure, black), [], [], [])
    return EngineStill(t_s, b'', [], analysis)


def _poster(timeline: Sequence[tuple[float, ...]], duration_s: float = 30.0) -> float | None:
    carry = Carry()
    for t_s, sharpness, exposure, *black in timeline:
        still = _still(t_s, sharpness, exposure, *black)
        assert isinstance(still.analysis, StillAnalysis)
        _keep(still, still.analysis, [], carry, duration_s, lambda t: f'k{t}', [])
    return carry.poster_pick().t_s


def test_a_dark_noisy_opening_does_not_win_over_a_lit_frame() -> None:
    timeline = [(0.0, 9000.0, 0.95), (2.0, 5000.0, 0.97), (4.0, 80.0, 0.05), (6.0, 60.0, 0.04)]
    assert _poster(timeline) == 4.0


def test_a_near_uniform_frame_does_not_win_over_a_real_one() -> None:
    timeline = [(0.0, 0.2, 0.0), (2.0, 0.4, 0.0), (15.0, 40.0, 0.1)]
    assert _poster(timeline) == 15.0


def test_when_the_first_third_is_all_dark_the_best_lit_frame_later_is_the_poster() -> None:
    timeline = [(0.0, 5.0, 0.99), (3.0, 7.0, 0.98), (15.0, 50.0, 0.1), (20.0, 90.0, 0.05)]
    assert _poster(timeline) == 20.0


def test_when_every_frame_is_dark_the_best_available_is_kept() -> None:
    timeline = [(0.0, 5.0, 0.99), (3.0, 20.0, 0.9), (15.0, 9.0, 0.95)]
    assert _poster(timeline) == 3.0


def test_the_pick_is_deterministic_and_prefers_the_sharper_lit_frame() -> None:
    timeline = [(1.0, 30.0, 0.1), (2.0, 70.0, 0.1), (3.0, 50.0, 0.1)]
    assert _poster(timeline) == _poster(timeline) == 2.0


def test_a_dim_frame_with_few_pure_black_pixels_does_not_win_over_a_lit_one() -> None:
    # w29 sintel_05: the poster had a dark share of 0.17 (under the bar) and a black colour share of 0.997
    # (mean luma 13.7 of 255); a lit frame of mean luma 44.8 and less texture was in the video.
    timeline = [(8.0, 20.0, 0.17, 0.997), (16.0, 14.0, 0.0, 0.0)]
    assert _poster(timeline) == 16.0


def test_when_every_frame_is_mostly_black_the_least_black_one_is_the_poster() -> None:
    timeline = [(4.0, 90.0, 0.2, 0.95), (8.0, 80.0, 0.2, 0.75), (12.0, 85.0, 0.2, 0.85)]
    assert _poster(timeline) == 8.0


def test_a_night_scene_with_a_third_black_is_still_usable() -> None:
    timeline = [(2.0, 30.0, 0.05, 0.4), (6.0, 12.0, 0.0, 0.0)]
    assert _poster(timeline) == 2.0
