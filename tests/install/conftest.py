"""The ``install_cli`` tests run only when asked for with ``-m install_cli`` (the rule is in ``tests/_tiers.py``):
they drive the command line of a real install, named by ``OP_TEST_INSTALL_DIR``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _tiers import deselect_unless_asked


if TYPE_CHECKING:
    import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    deselect_unless_asked(config, items, 'install_cli')
