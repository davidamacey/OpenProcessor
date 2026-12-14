"""The GPU tier runs only when asked for with ``-m gpu`` (the rule is in ``tests/_tiers.py``): it
needs a running Triton and frame engine, which no offline gate has."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _tiers import deselect_unless_asked


if TYPE_CHECKING:
    import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    deselect_unless_asked(config, items, 'gpu')
