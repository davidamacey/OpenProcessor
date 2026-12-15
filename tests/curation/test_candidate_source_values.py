"""Stored ``region_source`` / ``candidate_source`` provenance values.

A deployment's vendor names (``sam3``, ``lpr``) must never be
the *stored* candidate-source vocabulary. The worker's write sites must use the generic names.
"""

from __future__ import annotations

from src.config.region_source import (
    CANDIDATE_DETECTOR,
    CANDIDATE_DETECTOR_EXISTING,
    CANDIDATE_SEGMENTER,
    CANDIDATE_SEGMENTER_TEXT_HINT,
)


def test_candidate_source_constants_are_generic() -> None:
    assert CANDIDATE_SEGMENTER == 'segmenter'
    assert CANDIDATE_SEGMENTER_TEXT_HINT == 'segmenter_text_hint'
    assert CANDIDATE_DETECTOR == 'detector'
    assert CANDIDATE_DETECTOR_EXISTING == 'detector_existing'
    # The old vendor-named values must never leak back in.
    assert {
        CANDIDATE_SEGMENTER,
        CANDIDATE_SEGMENTER_TEXT_HINT,
        CANDIDATE_DETECTOR,
        CANDIDATE_DETECTOR_EXISTING,
    }.isdisjoint({'sam3', 'sam3_text_hint', 'lpr', 'lpr_existing'})
