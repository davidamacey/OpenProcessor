"""The vote over the frames of one object: the pure rules of ``src/domain/region_text.py``.

Readings are canaries (a character outside any plate format and 12 characters long), never a real
value. The vote function is ported from run R7's script, whose tests moved here with it.
"""

from __future__ import annotations

import datetime as dt
import uuid

import pytest

from src.domain.region_text import (
    TypedReadingsDisagreeError,
    VoteReading,
    best_single_frame,
    confidence_weighted_vote,
    decide_vote,
    split_by_window,
    vote_id_of,
)


CAN = 'CANARYAAAA01'
CAN_B = 'CANARYAAAA07'
T0 = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.UTC)


def r(
    text: str, mn: float, mean: float | None = None, probs: tuple[float, ...] | None = None
) -> VoteReading:
    return VoteReading(text, mn, mn if mean is None else mean, probs)


def test_vote_of_three_readings_beats_a_single_confident_wrong_frame() -> None:
    readings = [r(CAN_B, 0.95), r(CAN, 0.80), r(CAN, 0.80)]
    assert best_single_frame(readings).text == CAN_B
    result = confidence_weighted_vote(readings)
    assert result.text == CAN
    assert result.used_fallback is False


def test_vote_uses_per_character_probabilities() -> None:
    wrong = r(CAN_B, 0.99, 0.99, (0.99,) * 11 + (0.30,))
    right = r(CAN, 0.60, 0.80, (0.9,) * 11 + (0.60,))
    other = r(CAN_B, 0.99, 0.99, (0.99,) * 11 + (0.30,))
    assert confidence_weighted_vote([wrong, right, other]).text == CAN_B
    assert confidence_weighted_vote([wrong, right]).text == CAN


def test_one_reading_is_returned_as_the_best_frame() -> None:
    result = confidence_weighted_vote([r(CAN, 0.5)])
    assert (result.text, result.n_readings, result.used_fallback) == (CAN, 1, True)


def test_two_equal_readings_vote_for_themselves() -> None:
    result = confidence_weighted_vote([r(CAN, 0.4), r(CAN, 0.9)])
    assert (result.text, result.used_fallback) == (CAN, False)


def test_an_exact_tie_falls_back_to_the_best_single_frame() -> None:
    result = confidence_weighted_vote([r(CAN, 0.8), r(CAN_B, 0.8)])
    assert (result.text, result.used_fallback) == (CAN, True)


def test_vote_recovers_a_dropped_character_and_drops_a_spurious_one() -> None:
    assert confidence_weighted_vote([r(CAN, 0.7), r('CANARYAAAA1', 0.7), r(CAN, 0.7)]).text == CAN
    spurious = r('CANARYAAAA01X', 0.7)
    assert confidence_weighted_vote([r(CAN, 0.7), spurious, r(CAN, 0.7)]).text == CAN


def test_vote_refuses_no_readings() -> None:
    with pytest.raises(ValueError, match='no readings'):
        confidence_weighted_vote([])


# ---- the group's decision ---------------------------------------------------------------------------


def test_the_aligned_vote_decides_a_group_and_counts_the_frames_that_agree() -> None:
    readings = [r(CAN_B, 0.95), r(CAN, 0.80), r(CAN, 0.70)]
    vote = decide_vote('aligned_vote', readings, (), min_frames=2)
    assert vote is not None
    assert (vote.text, vote.n_frames, vote.n_agree, vote.typed) == (CAN, 3, 2, False)
    assert vote.conf_char_min == pytest.approx(0.80)
    assert vote.confidence == pytest.approx(0.75)


def test_best_frame_takes_the_reading_with_the_strongest_weakest_character() -> None:
    readings = [r(CAN_B, 0.95), r(CAN, 0.80), r(CAN, 0.70)]
    vote = decide_vote('best_frame', readings, (), min_frames=2)
    assert vote is not None
    assert (vote.text, vote.n_agree) == (CAN_B, 1)


def test_a_typed_member_decides_the_group_whatever_the_vote_says() -> None:
    readings = [r(CAN_B, 0.99), r(CAN_B, 0.99)]
    vote = decide_vote('aligned_vote', readings, (CAN,), min_frames=2)
    assert vote is not None
    assert (vote.text, vote.typed, vote.n_frames, vote.n_agree) == (CAN, True, 3, 1)


def test_typed_members_that_disagree_decide_nothing() -> None:
    with pytest.raises(TypedReadingsDisagreeError):
        decide_vote('aligned_vote', [r(CAN, 0.9)], (CAN, CAN_B), min_frames=2)


def test_a_group_below_the_smallest_size_has_no_vote() -> None:
    assert decide_vote('aligned_vote', [r(CAN, 0.9)], (), min_frames=2) is None
    assert decide_vote('aligned_vote', [r(CAN, 0.9)], (CAN,), min_frames=3) is None


def test_the_method_off_decides_nothing() -> None:
    assert decide_vote('off', [r(CAN, 0.9), r(CAN, 0.8)], (), min_frames=2) is None


def test_the_same_frames_decide_the_same_vote_in_any_order() -> None:
    readings = [r(CAN_B, 0.95), r(CAN, 0.80), r(CAN, 0.70)]
    first = decide_vote('aligned_vote', readings, (), min_frames=2)
    assert first == decide_vote('aligned_vote', list(reversed(readings)), (), min_frames=2)


# ---- the burst window and the vote id ---------------------------------------------------------------


def _at(seconds: float) -> dt.datetime:
    return T0 + dt.timedelta(seconds=seconds)


def test_photos_further_apart_than_the_window_fall_into_separate_chains() -> None:
    frames = [(1, _at(0)), (2, _at(4)), (3, _at(8)), (4, _at(30)), (5, _at(33))]
    assert split_by_window(frames, 5.0) == [[1, 2, 3], [4, 5]]


def test_a_gap_equal_to_the_window_keeps_the_chain() -> None:
    assert split_by_window([(1, _at(0)), (2, _at(5))], 5.0) == [[1, 2]]


def test_a_photo_with_no_capture_time_is_in_no_chain() -> None:
    assert split_by_window([(1, _at(0)), (2, None), (3, _at(1))], 5.0) == [[1, 3]]


def test_the_chains_do_not_depend_on_the_order_given() -> None:
    frames = [(3, _at(8)), (1, _at(0)), (2, _at(4))]
    assert split_by_window(frames, 5.0) == [[1, 2, 3]]


def test_a_vote_id_is_the_same_for_the_same_members_and_method_and_differs_otherwise() -> None:
    project = uuid.UUID('00000000-0000-4000-8000-000000000001')
    a = vote_id_of(project, [5, 3, 9], 'aligned_vote')
    assert a == vote_id_of(project, [9, 3, 5], 'aligned_vote')
    assert a != vote_id_of(project, [3, 5], 'aligned_vote')
    assert a != vote_id_of(project, [3, 5, 9], 'best_frame')
    assert a != vote_id_of(uuid.UUID(int=2), [3, 5, 9], 'aligned_vote')
