"""The shared per-class counts behind ``GET /classes`` and ``GET /stats/classes``."""

from __future__ import annotations

from src.services.curation.class_counts import ClassCounts


def test_trainable_is_validated_minus_holdout_minus_excluded() -> None:
    counts = ClassCounts(
        count={7: 30, 9: 4},
        validated={7: 20},
        validated_test_holdout={7: 5},
        validated_excluded={7: 2},
    )
    assert counts.trainable(7) == 13
    assert counts.trainable(9) == 0
    assert counts.trainable(404) == 0
