"""The exclude reason vocabulary lives in the domain and agrees with the constants code names."""

from __future__ import annotations

from typing import get_args

from src.domain.exclude_reasons import ExcludeReason
from src.domain.item_geometry import NOT_AN_OBJECT
from src.schemas.curation.exclusion import EXCLUDE_REASON_CONFIRMS, EXCLUDE_REASON_LABELS


def test_the_literal_spells_the_not_an_object_constant() -> None:
    assert NOT_AN_OBJECT in get_args(ExcludeReason)


def test_every_reason_has_a_label_and_a_confirm_names_only_a_reason() -> None:
    reasons = set(get_args(ExcludeReason))
    assert set(EXCLUDE_REASON_LABELS) == reasons
    assert set(EXCLUDE_REASON_CONFIRMS) <= reasons


def test_left_out_of_training_is_a_reason() -> None:
    assert 'left_out_of_training' in get_args(ExcludeReason)
