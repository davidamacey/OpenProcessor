"""The kits' one generic test-stack password: a default that passes the default length rule, and one override."""

from __future__ import annotations

from typing import TYPE_CHECKING

from scripts.bench import _test_password as tp


if TYPE_CHECKING:
    import pytest


def test_the_default_passes_the_default_length_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(tp.TEST_PASSWORD_VAR, raising=False)
    assert tp.generic_password() == tp.DEFAULT_TEST_PASSWORD
    assert len(tp.DEFAULT_TEST_PASSWORD) >= 8  # the default OP_PASSWORD_MIN_LENGTH


def test_the_variable_overrides_it_and_an_empty_one_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(tp.TEST_PASSWORD_VAR, 'my-own-test-pw')
    assert tp.generic_password() == 'my-own-test-pw'
    monkeypatch.setenv(tp.TEST_PASSWORD_VAR, '')
    assert tp.generic_password() == tp.DEFAULT_TEST_PASSWORD
