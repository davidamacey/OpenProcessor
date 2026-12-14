"""The ``image`` tests run only when asked for with ``-m image`` (the rule is in ``tests/_tiers.py``):
they run inside built images, named by ``OP_LIBRARY_RENDER_IMAGE``, ``OP_API_IMAGE`` and
``OP_TRAINER_IMAGE``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _tiers import deselect_unless_asked


if TYPE_CHECKING:
    import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    deselect_unless_asked(config, items, 'image')
