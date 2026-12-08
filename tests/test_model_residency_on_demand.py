"""The two settings that replace the ingest load profile: ``OP_TRITON_ON_DEMAND`` and ``OP_TRITON_PRELOAD``."""

from __future__ import annotations

import pytest

from src.clients import model_residency as residency


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_TRITON_ON_DEMAND', raising=False)
    monkeypatch.delenv('OP_TRITON_PRELOAD', raising=False)


@pytest.mark.parametrize(
    ('value', 'expected'), [('true', True), ('1', True), ('false', False), ('', False)]
)
def test_on_demand_reads_a_boolean(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', value)
    assert residency.on_demand() is expected


def test_on_demand_is_off_when_unset() -> None:
    assert residency.on_demand() is False


def test_the_preload_list_is_split_on_commas_and_trimmed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRITON_PRELOAD', ' a, b ,,c')
    assert residency.preloaded_models() == frozenset({'a', 'b', 'c'})


def test_an_unset_or_blank_preload_list_is_unknown_not_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert residency.preloaded_models() is None
    monkeypatch.setenv('OP_TRITON_PRELOAD', ' ')
    assert residency.preloaded_models() is None
