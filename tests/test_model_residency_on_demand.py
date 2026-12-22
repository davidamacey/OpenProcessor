"""The start list: ``OP_MODEL_PRELOAD``."""

from __future__ import annotations

import pytest

from src.clients import model_residency as residency


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_MODEL_PRELOAD', raising=False)


def test_the_preload_list_is_split_on_commas_and_trimmed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MODEL_PRELOAD', ' a, b ,,c')
    assert residency.preloaded_models() == frozenset({'a', 'b', 'c'})


def test_an_unset_or_blank_preload_list_is_unknown_not_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert residency.preloaded_models() is None
    monkeypatch.setenv('OP_MODEL_PRELOAD', ' ')
    assert residency.preloaded_models() is None
