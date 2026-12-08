"""When a meaning may name an event, from the scores the owner's library measured (pure)."""

from __future__ import annotations

from dataclasses import dataclass

from src.domain.meaning_evidence import leader, supported
from src.schemas.curation.memories_profile import MemoriesProfileBody


RULE = MemoriesProfileBody().theme_evidence


@dataclass(frozen=True)
class Claim:
    score: float
    share: float | None


def test_a_weak_match_on_a_scenic_drive_does_not_name_the_event() -> None:
    # the measured claim: score 0.152 (under the encoder's phrase floor), share 0.61
    assert supported([Claim(0.152, 0.611)], RULE) == []
    assert leader([Claim(0.152, 0.611)], RULE) is None


def test_a_strong_and_widely_supported_match_names_the_event() -> None:
    claim = Claim(0.245, 0.877)
    assert supported([claim], RULE) == [claim]
    assert leader([claim], RULE) is claim


def test_a_match_only_a_few_photos_support_does_not_name_the_event() -> None:
    assert leader([Claim(0.25, 0.5)], RULE) is None


def test_a_claim_with_no_share_is_not_supported() -> None:
    assert leader([Claim(0.25, None)], RULE) is None


def test_a_claim_that_does_not_lead_the_second_best_by_the_margin_names_nothing() -> None:
    best, near = Claim(0.250, 0.8), Claim(0.245, 0.9)
    assert leader([near, best], RULE) is None
    assert leader([best, Claim(0.25 - RULE.margin - 0.001, 0.9)], RULE) is best


def test_the_second_best_may_be_unsupported_and_still_block_the_lead() -> None:
    assert leader([Claim(0.250, 0.8), Claim(0.249, 0.1)], RULE) is None


def test_no_claim_names_nothing() -> None:
    assert leader([], RULE) is None
