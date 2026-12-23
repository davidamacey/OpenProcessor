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

import importlib.util
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    import pytest


def asked_for(expression: str, marker: str) -> bool:
    """Whether ``-m`` names ``marker`` other than as ``not marker``."""
    return re.search(rf'(?<!not )\b{re.escape(marker)}\b', expression) is not None


def deselect_unless_asked(config: pytest.Config, items: list[pytest.Item], marker: str) -> None:
    if asked_for(config.getoption('markexpr') or '', marker):
        return
    kept: list[pytest.Item] = []
    dropped: list[pytest.Item] = []
    for item in items:
        (kept if item.get_closest_marker(marker) is None else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


_TIERS_SCRIPT: Final = Path(__file__).resolve().parents[1] / 'scripts' / 'test' / 'tiers.py'
_MARKER_SUBSTITUTION: Final = re.compile(r'"\$+\(.*?tiers\.py marker ([\w-]+)\)"')


def tiers_module():
    spec = importlib.util.spec_from_file_location('op_tiers', _TIERS_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules['op_tiers'] = module
    spec.loader.exec_module(module)
    return module


def resolve_tier_markers(text: str) -> str:
    """``text`` with each ``-m "$(... tiers.py marker TIER)"`` of a runner replaced by the quoted ``-m``
    expression the tier list gives that tier, so a test reads a CI job or a Makefile target as it runs."""
    tiers = tiers_module()
    by_name = {tier.name: tier for tier in tiers.load()}

    def expression(match: re.Match[str]) -> str:
        return f"'{tiers.marker_expression(by_name[match.group(1)])}'"

    return _MARKER_SUBSTITUTION.sub(expression, text)
