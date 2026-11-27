"""The seeded image cut follows the frame encoder: PE re-saved copies stack at 0.92 (research
note near_duplicate_detection.md, section 10); an encoder the research did not measure keeps 0.98."""

from __future__ import annotations

from src.schemas.curation.near_duplicates import NearDupProfileBody
from src.services.near_duplicates.profiles import default_profile_body


def test_a_pe_project_is_seeded_at_the_recompression_cut() -> None:
    body = default_profile_body('pe_core_l14_336')
    assert (body.image.dedup_cosine, body.image.leak_cosine) == (0.92, 0.92)
    assert body.image.k == NearDupProfileBody().image.k
    assert body.item == NearDupProfileBody().item


def test_an_unmeasured_encoder_keeps_the_shipped_cut() -> None:
    assert default_profile_body('mobileclip2_s2') == NearDupProfileBody()
