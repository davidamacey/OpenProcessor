"""The ``differential`` tests run only when asked for with ``-m differential`` (the rule is in
``tests/_tiers.py``): they need a reference stack and a candidate stack."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _tiers import deselect_unless_asked


if TYPE_CHECKING:
    import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    deselect_unless_asked(config, items, 'differential')
