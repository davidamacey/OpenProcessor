"""No two rows of the open-vocabulary form carry the same label: a screen reader and a person
tell the rows apart by it."""

from __future__ import annotations

from collections import Counter

from src.routers.curation._open_vocab_schema import build_open_vocab_schema


def test_every_row_has_its_own_label() -> None:
    labels = Counter(f.label for f in build_open_vocab_schema().fields)
    assert [label for label, n in labels.items() if n > 1] == []
