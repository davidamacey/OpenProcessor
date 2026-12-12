"""The poster of a video is never a dark or near-uniform frame (w26 gate: 11 of 379 posters had a mean luma
under 16) and never a frame next to a scene cut. Synthetic timelines through ``assemble_window``, the rule that
chooses the poster candidate."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.services.library.video.analyse_job import State
from src.services.library.video.analyse_stills import StillAnalysis, frame_quality
from src.services.library.video.analyse_window import Carry, EngineStill, assemble_window


if TYPE_CHECKING:
    from collections.abc import Sequence


def _still(t_s: float, sharpness: float, exposure: float, *more: float) -> EngineStill:
    """A still; ``more`` is the black share, then the shot (a vector per shot, so a new shot is a new segment)."""
    black, shot = (*more, 0.0, 0.0)[:2]
    vector = [1.0 if i == int(shot) else 0.0 for i in range(8)]
    analysis = StillAnalysis(vector, frame_quality(sharpness, exposure, black), [], [], [])
    return EngineStill(t_s, b'', [], analysis)


def _run(
    timeline: Sequence[tuple[float, ...]], duration_s: float = 30.0, *, per_window: int = 100
) -> tuple[Carry, set[str], set[str]]:
    """Feed the timeline in windows of ``per_window`` stills; return the carry settled at the end of the video,
    the keys written and the keys deleted."""
    carry = Carry()
    written: set[str] = set()
    deleted: set[str] = set()
    for first in range(0, len(timeline), per_window):
        stills = [
            _still(t_s, sharpness, exposure, *rest)
            for t_s, sharpness, exposure, *rest in timeline[first : first + per_window]
        ]
        done = assemble_window(
            stills, [], base=0, carry=carry, duration_s=duration_s, end_s=0.0,
            still_key=lambda t: f'k{t}',
        )  # fmt: skip
        written.update(done.to_write)
        deleted.update(done.to_delete)
    deleted.update(carry.settle())
    return carry, written, deleted


def _poster(timeline: Sequence[tuple[float, ...]], duration_s: float = 30.0) -> float | None:
    return _run(timeline, duration_s)[0].poster_pick().t_s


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


# A cut lies between two sampled stills; the two on either side of it are next to it (shot is the fifth value).
def test_a_still_on_a_cut_is_not_the_poster() -> None:
    # 4.0 is the best but is the first still of a new shot; 2.0 is the last of the one before it (also next to it)
    timeline = [(0.0, 20.0, 0.1, 0.0, 0), (2.0, 60.0, 0.1, 0.0, 0), (4.0, 90.0, 0.1, 0.0, 1),
                (6.0, 40.0, 0.1, 0.0, 1), (8.0, 30.0, 0.1, 0.0, 1)]  # fmt: skip
    assert _poster(timeline) == 6.0


def test_the_last_still_before_a_cut_is_not_the_poster() -> None:
    timeline = [(0.0, 20.0, 0.1, 0.0, 0), (2.0, 30.0, 0.1, 0.0, 0), (4.0, 90.0, 0.1, 0.0, 0),
                (6.0, 40.0, 0.1, 0.0, 1), (8.0, 25.0, 0.1, 0.0, 1)]  # fmt: skip
    assert _poster(timeline) == 2.0


def test_the_best_still_wins_when_the_video_has_no_cut() -> None:
    timeline = [(0.0, 20.0, 0.1), (2.0, 60.0, 0.1), (4.0, 90.0, 0.1), (6.0, 40.0, 0.1)]
    assert _poster(timeline) == 4.0


def test_the_last_still_of_the_video_is_a_candidate() -> None:
    timeline = [(0.0, 20.0, 0.1), (2.0, 90.0, 0.1)]
    assert _poster(timeline, duration_s=6.0) == 2.0


def test_when_every_candidate_is_next_to_a_cut_the_best_still_is_the_poster() -> None:
    # the first third (to 10 s) is three one-still shots: every candidate has a cut before or after it
    timeline = [(0.0, 20.0, 0.1, 0.0, 0), (2.0, 80.0, 0.1, 0.0, 1), (4.0, 50.0, 0.1, 0.0, 2),
                (20.0, 99.0, 0.1, 0.0, 3)]  # fmt: skip
    carry, _, _ = _run(timeline)
    assert carry.poster.key is None
    assert carry.poster_pick().t_s == 20.0


def test_a_cut_between_windows_counts() -> None:
    timeline = [(0.0, 20.0, 0.1, 0.0, 0), (2.0, 90.0, 0.1, 0.0, 0), (4.0, 60.0, 0.1, 0.0, 1),
                (6.0, 40.0, 0.1, 0.0, 1), (8.0, 30.0, 0.1, 0.0, 1)]  # fmt: skip
    assert _run(timeline, per_window=2)[0].poster_pick().t_s == 6.0
    assert _run(timeline, per_window=1)[0].poster_pick().t_s == 6.0


def test_the_stills_that_are_not_the_poster_are_deleted_and_the_poster_is_stored() -> None:
    timeline = [(0.0, 20.0, 0.1, 0.0, 0), (2.0, 90.0, 0.1, 0.0, 0), (4.0, 60.0, 0.1, 0.0, 1),
                (6.0, 40.0, 0.1, 0.0, 1), (8.0, 30.0, 0.1, 0.0, 1)]  # fmt: skip
    carry, written, deleted = _run(timeline)
    # the poster and the best still anywhere (the fallback) stay on disk; every other candidate is gone
    assert written - deleted == {'k6.0', 'k2.0'}
    assert carry.fallback.key == 'k2.0'


def test_the_pending_still_and_the_last_segment_survive_a_checkpoint() -> None:
    carry, _, _ = _run([(0.0, 20.0, 0.1, 0.0, 0), (2.0, 90.0, 0.1, 0.0, 0)], per_window=2)
    carry.pending.take(2.0, 90.0, 'k2.0', face=False, boxed=False)
    state = State(carry=carry)
    again = State.load(json.loads(json.dumps(state.wire()))).carry
    assert again.pending == carry.pending
    assert again.prev_segment == carry.prev_segment == 0
