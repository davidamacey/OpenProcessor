"""The seeded image cut follows the frame encoder: MobileCLIP2-S2 re-saved copies stack at 0.965
(research note near_duplicate_detection.md, section 11); PE and an encoder the research did not
measure keep 0.98."""

from __future__ import annotations

import pytest

from src.schemas.curation.near_duplicates import NearDupProfileBody
from src.services.near_duplicates.profiles import default_profile_body


def test_a_mobileclip_project_is_seeded_at_the_recompression_cut() -> None:
    body = default_profile_body('mobileclip2_s2')
    assert (body.image.dedup_cosine, body.image.leak_cosine) == (0.965, 0.965)
    assert body.image.k == NearDupProfileBody().image.k
    assert body.item == NearDupProfileBody().item


@pytest.mark.parametrize('model_key', ['pe_core_l14_336', 'not_a_measured_encoder'])
def test_any_other_encoder_keeps_the_shipped_cut(model_key: str) -> None:
    assert default_profile_body(model_key) == NearDupProfileBody()
