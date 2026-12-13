"""The closed-eyes cut of plan 17 (``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` section 3.1)."""

from __future__ import annotations

from src.domain import face_expressions


def test_the_closed_eyes_cut_is_the_full_set_cut_of_r5c() -> None:
    # R5c in docs/research/photo_quality_eval.md: the cut at precision 0.95 on all 2,386 faces of the set
    assert face_expressions.EYES_CLOSED_CUT == 0.3456573486328125


def test_the_cut_is_a_score_between_zero_and_one() -> None:
    assert 0.0 < face_expressions.EYES_CLOSED_CUT < 1.0
