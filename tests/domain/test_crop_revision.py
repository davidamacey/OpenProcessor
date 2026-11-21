"""``crop_revision``: the token an item's vector and thumbnail are keyed by, a digest of its box."""

from __future__ import annotations

import numpy as np

from src.domain.item_geometry import crop_revision


BOX = (0.1, 0.1, 0.5, 0.5)


def test_the_same_box_gives_the_same_token_and_a_moved_box_another() -> None:
    assert crop_revision(BOX) == crop_revision(list(BOX))
    assert crop_revision((0.12, 0.1, 0.52, 0.5)) != crop_revision(BOX)


def test_a_box_read_back_from_a_real_column_gives_the_token_of_the_box_written() -> None:
    stored = tuple(float(np.float32(v)) for v in BOX)  # what a PostgreSQL real[] hands back
    assert crop_revision(stored) == crop_revision(BOX)


def test_the_token_fits_the_integer_column_of_a_vector() -> None:
    tokens = {crop_revision((n / 1000, 0.1, 0.9, 0.9)) for n in range(500)}
    assert all(-(2**31) <= t < 2**31 for t in tokens)
    assert len(tokens) == 500
