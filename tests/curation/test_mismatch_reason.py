"""DQ-m4: the Mismatches queue says why each item is there.

A ``vlm_unmatched`` item whose VLM answer *is* a registry class name (the
label-batch path routes low-confidence answers to review instead of
applying them) was served the reason "VLM's reply did not match any
registry class", which is false for it.
"""

from __future__ import annotations

from src.services.curation.review_reasons import mismatch_reason


def test_mismatch_reason_rules() -> None:
    names = frozenset({'suv'})
    default = 'default'
    assert mismatch_reason({'vlm_raw_class': 'zeppelin'}, names, default) == default
    assert 'registry class' in mismatch_reason({'vlm_raw_class': 'suv'}, names, default)
    # The raw label is the fallback when no raw class was stored.
    assert 'registry class' in mismatch_reason({'vlm_raw_label': 'suv'}, names, default)
    assert 'no class answer' in mismatch_reason({}, names, default)
