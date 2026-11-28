"""What culling suggests for one photo: each reason, its measured value and limit, and what never is."""

from __future__ import annotations

import pytest

from src.domain.culling import (
    BEST_LABEL,
    BLUR_LABEL,
    COPY_LABEL,
    EXPOSURE_LABEL,
    UTILITY_LABEL,
    Facts,
    Reason,
    Thresholds,
    judge,
)


LIMITS = Thresholds(blur_max=30.0, exposure_max=0.25, duplicate_of_top=True)


def _labels(facts: Facts, limits: Thresholds = LIMITS) -> list[str]:
    return [r.label for r in judge(facts, limits).reasons]


def test_a_blurry_photo_is_a_reject_with_the_value_and_the_limit() -> None:
    verdict = judge(Facts(sharpness=12.5), LIMITS)
    assert verdict.suggest == 'reject'
    (reason,) = verdict.reasons
    assert (reason.label, reason.value, reason.threshold) == (BLUR_LABEL, 12.5, 30.0)


def test_a_photo_at_the_limit_is_not_blurry() -> None:
    assert judge(Facts(sharpness=30.0), LIMITS).suggest == 'none'


def test_a_blur_limit_of_zero_suggests_none() -> None:
    assert judge(Facts(sharpness=0.1), Thresholds(0.0, 0.25, True)).suggest == 'none'


def test_a_photo_with_no_measured_sharpness_is_never_blurry() -> None:
    assert judge(Facts(sharpness=None), LIMITS).suggest == 'none'


def test_a_screenshot_or_document_is_a_reject_with_its_served_reason() -> None:
    verdict = judge(Facts(utility=True), LIMITS)
    assert (verdict.suggest, [r.label for r in verdict.reasons]) == ('reject', [UTILITY_LABEL])
    assert verdict.utility


def test_a_near_copy_is_a_reject_only_while_the_profile_asks_for_it() -> None:
    assert _labels(Facts(role='copy')) == [COPY_LABEL]
    assert judge(Facts(role='copy'), Thresholds(30.0, 0.25, False)).suggest == 'none'


def test_the_top_of_a_stack_is_a_pick() -> None:
    verdict = judge(Facts(role='top', sharpness=80.0), LIMITS)
    assert (verdict.suggest, [r.label for r in verdict.reasons]) == ('pick', [BEST_LABEL])


def test_a_blurry_top_is_a_reject_not_a_pick() -> None:
    assert judge(Facts(role='top', sharpness=3.0), LIMITS).suggest == 'reject'


def test_clipped_pixels_add_a_reason_to_a_reject_and_suggest_nothing_alone() -> None:
    assert _labels(Facts(sharpness=3.0, exposure=0.6)) == [BLUR_LABEL, EXPOSURE_LABEL]
    assert judge(Facts(exposure=0.9), LIMITS).suggest == 'none'
    assert _labels(Facts(sharpness=3.0, exposure=0.1)) == [BLUR_LABEL]


def test_a_photo_in_no_stack_with_nothing_wrong_has_no_suggestion() -> None:
    verdict = judge(Facts(sharpness=90.0, exposure=0.0), LIMITS)
    assert (verdict.suggest, verdict.reasons) == ('none', [])


@pytest.mark.parametrize(
    ('facts', 'earlier'),
    [
        (Facts(utility=True, role='copy'), True),
        (Facts(sharpness=1.0, role='copy'), True),
        (Facts(role='copy'), False),
        (Facts(role='top'), False),
    ],
)
def test_the_stack_pass_leaves_what_an_earlier_pass_lists(facts: Facts, earlier: bool) -> None:
    assert judge(facts, LIMITS).earlier is earlier


def test_a_measured_reason_reads_as_a_sentence_without_the_numbers() -> None:
    blurry = Reason(BLUR_LABEL, 0.12, 0.3)
    clipped = Reason(EXPOSURE_LABEL, 0.38, 0.25)
    for reason in (blurry, clipped):
        assert not any(ch.isdigit() for ch in reason.sentence), reason.sentence
    assert Reason(COPY_LABEL).sentence == COPY_LABEL
