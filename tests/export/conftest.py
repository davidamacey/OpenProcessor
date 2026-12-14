"""The ``export`` tests run only when asked for with ``-m export`` (the rule is in ``tests/_tiers.py``):
they need the packages and real weights of the export image, which no offline gate has."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _tiers import deselect_unless_asked


if TYPE_CHECKING:
    import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    deselect_unless_asked(config, items, 'export')
