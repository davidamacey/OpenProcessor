"""The bucketed near-duplicate scorer and its threshold are gone (4A-6); the other scorers stay."""

from __future__ import annotations

import importlib

import pytest

from src.services.curation.item_scores import SCORER_METADATA, available_scorers, get_scorer


def test_near_dup_is_not_a_scorer() -> None:
    assert 'near_dup' not in available_scorers()
    assert 'near_dup' not in SCORER_METADATA
    with pytest.raises(ValueError, match='unknown crop scorer'):
        get_scorer('near_dup')
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('src.services.curation.item_scores.near_dup')


def test_the_other_scorers_still_resolve() -> None:
    assert available_scorers() == ['mistakenness', 'uniqueness']
    for name in available_scorers():
        assert get_scorer(name).name == name
