"""The start list: ``OP_MODEL_PRELOAD``."""

from __future__ import annotations

import pytest

from src.clients import model_residency as residency
from src.config.footprint import SMALL_MIN_FREE_MIB
from src.domain import model_sets


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_MODEL_PRELOAD', raising=False)


def test_the_preload_list_is_split_on_commas_and_trimmed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MODEL_PRELOAD', ' a, b ,,c')
    assert residency.preloaded_models() == frozenset({'a', 'b', 'c'})


def test_an_unset_or_blank_preload_list_is_the_start_list_of_a_large_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = frozenset(model_sets.start_list(encoder='pe', faces=True, free_mib=SMALL_MIN_FREE_MIB))
    assert residency.preloaded_models() == start
    monkeypatch.setenv('OP_MODEL_PRELOAD', ' ')
    assert residency.preloaded_models() == start
