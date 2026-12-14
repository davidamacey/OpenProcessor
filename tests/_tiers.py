"""One rule for the tests that belong to a tier and never to a default run.

Every offline gate starts pytest with its own ``-m 'not live and not families ...'`` expression
(Makefile, CI, CONTRIBUTING.md, CLAUDE.md), and an explicit ``-m`` replaces the one in ``pyproject.toml``
(pytest docs, "How to mark test functions with attributes"; ``-m`` takes a marker expression). A tier
marker listed there would therefore select nothing by itself: a test marked ``export``, ``image``,
``host_data``, ``gpu`` or ``differential`` runs only when the expression asks for the marker by name,
and is otherwise deselected, which pytest reports as *deselected*, never as *skipped*.

A folder's ``conftest.py`` calls :func:`deselect_unless_asked` from its ``pytest_collection_modifyitems``
hook for the markers its tests carry.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import pytest


def asked_for(expression: str, marker: str) -> bool:
    """Whether ``-m`` names ``marker`` other than as ``not marker``."""
    return re.search(rf'(?<!not )\b{re.escape(marker)}\b', expression) is not None


def deselect_unless_asked(config: pytest.Config, items: list[pytest.Item], marker: str) -> None:
    if asked_for(config.getoption('markexpr') or '', marker):
        return
    dropped = [i for i in items if i.get_closest_marker(marker) is not None]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = [i for i in items if i.get_closest_marker(marker) is None]
