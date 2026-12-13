"""The cuts of plan 17 (``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` section 3.1: the closed-eyes cut of
R5c, the smile cut of R5) and how a photo's counts are made (section 3.4)."""

from __future__ import annotations

from src.domain.face_expressions import (
    EYES_CLOSED_CUT,
    MAIN_FACE_SHARE,
    SMILE_CUT,
    FaceTrait,
    PhotoCounts,
    is_closed,
    is_smiling,
    judged,
    photo_counts,
)


def _face(side: float, closed: float | None, smile: float | None) -> FaceTrait:
    return FaceTrait(side, closed, smile)


def test_the_closed_eyes_cut_is_the_full_set_cut_of_r5c() -> None:
    # R5c in docs/research/photo_quality_eval.md: the cut at precision 0.95 on all 2,386 faces of the set
    assert EYES_CLOSED_CUT == 0.3456573486328125


def test_the_smile_cut_is_the_full_set_cut_of_r5_and_the_main_face_share_is_half() -> None:
    assert SMILE_CUT == 0.3236
    assert MAIN_FACE_SHARE == 0.5


def test_the_cut_is_a_score_between_zero_and_one() -> None:
    assert 0.0 < EYES_CLOSED_CUT < 1.0
    assert 0.0 < SMILE_CUT < 1.0


def test_a_score_at_the_cut_counts() -> None:
    assert is_closed(EYES_CLOSED_CUT)
    assert not is_closed(EYES_CLOSED_CUT - 1e-6)
    assert is_smiling(SMILE_CUT)
    assert not is_smiling(SMILE_CUT - 1e-6)


def test_a_face_is_judged_only_when_both_scores_are_there() -> None:
    assert judged(0.1, 0.2)
    assert not judged(None, None)
    assert not judged(0.1, None)


def test_a_photo_with_no_face_has_counts_of_zero() -> None:
    assert photo_counts([]) == PhotoCounts(0, 0, 0)


def test_the_counts_take_the_judged_main_faces() -> None:
    faces = [
        _face(200, 0.9, 0.1),  # main, closed
        _face(150, 0.1, 0.9),  # main, smiling
        _face(100, 0.1, 0.1),  # exactly half the largest side: main, neither
        _face(99, 0.9, 0.9),  # a stranger in the background: not counted
    ]
    assert photo_counts(faces) == PhotoCounts(judged=3, closed=1, smiling=1)


def test_a_face_not_judged_is_in_no_count_but_still_sets_the_main_face_size() -> None:
    faces = [_face(300, None, None), _face(120, 0.9, 0.9), _face(160, 0.1, 0.9)]
    # the largest face (300) was not judged; main faces are the ones of at least 150, so only the third counts
    assert photo_counts(faces) == PhotoCounts(judged=1, closed=0, smiling=1)


def test_a_photo_whose_faces_are_all_unjudged_has_zero_judged() -> None:
    assert photo_counts([_face(80, None, None)]) == PhotoCounts(0, 0, 0)
