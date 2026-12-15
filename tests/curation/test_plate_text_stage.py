"""The region stage gives a reading its confidence tier from the profile's cut."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from scripts.curation.worker.region_text_stage import apply_region_text, apply_text_hint_fallback
from src.services.curation.item_cuts import ItemCuts
from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
from src.services.detection.region_text import TEXT_BOX_ATTRS, OcrLine
from src.services.detection.region_text_rules import region_text_rules
from tests._fake_args import fake_as


READING = 'QW3RT7YU1OP9'
CUT = 0.9997


class _Cuts:
    async def load(self, _boxes: Any) -> None:
        return None

    def jpeg(self, _box: Any) -> bytes:
        return b'region'


class _Ocr:
    def __init__(self, char_min: float | None) -> None:
        self._char_min = char_min

    async def read_region_lines(self, _jpeg: bytes, *, min_height: int) -> list[OcrLine]:
        return [OcrLine(READING, (0.1, 0.3, 0.9, 0.7), 0.95, 1.0, self._char_min)]


async def _apply(char_min: float | None, cut: float) -> dict[str, Any]:
    profile = dataclasses.replace(
        NEUTRAL_REGION_PROFILE, text_reader='ocr', text_len_max=0, text_confident_char_min=cut
    )
    doc: dict[str, Any] = {}
    await apply_region_text(
        doc,
        ocr=fake_as(PaddleOcrTextRecognizer, _Ocr(char_min)),
        cuts=fake_as(ItemCuts, _Cuts()),
        region_in_crop=(0.0, 0.0, 1.0, 1.0),
        profile=profile,
        crop_id='c1',
        vlm_text=None,
        vlm_confidence=None,
        vlm_available=False,
        vlm_model=None,
    )
    return doc


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('char_min', 'cut', 'tier'),
    [
        (0.9998, CUT, 'confident'),
        (0.9996, CUT, 'partial'),
        (None, CUT, 'partial'),
        (1.0, 0.0, 'partial'),
    ],
)
async def test_a_reading_gets_the_tier_of_its_weakest_character_and_the_profile_cut(
    char_min: float | None, cut: float, tier: str
) -> None:
    doc = await _apply(char_min, cut)

    assert doc['text'] == READING
    assert doc['text_tier'] == tier


def test_a_hinted_reading_with_no_character_probability_is_partial() -> None:
    profile = dataclasses.replace(
        NEUTRAL_REGION_PROFILE, text_reader='ocr', text_len_max=0, text_confident_char_min=CUT
    )
    doc: dict[str, Any] = {}

    apply_text_hint_fallback(
        doc,
        text=READING,
        confidence=0.9,
        profile=profile,
        rules=region_text_rules(profile),
    )

    assert doc['text_tier'] == 'partial'


def test_the_attributes_a_reading_resets_name_the_tier_and_the_vote_fields() -> None:
    assert {'text_tier', 'text_frames', 'text_frames_agree', 'text_vote_id'} <= set(TEXT_BOX_ATTRS)
