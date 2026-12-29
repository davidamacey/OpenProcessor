"""The time one test may take: a short default for the Docker-free unit tests, 400 s where a test needs it.

``timeout`` in ``pyproject.toml`` is the budget of a unit test. The tiers that wait on something outside the
process (a database seeding 100,000 photos, the live harness, a model download, the native binary, two
stacks), the folder of tests that run the real installer script (up to 180 s a run, ``Shimmed.run``) and
the folder of tests that convert and build real models (``tests/export``: 145 s for one conversion at
16 workers on a loaded host) have the 400 s they always had, set here once. One test that needs more carries its own
``pytest.mark.timeout``, which this module never overrides: pytest-timeout takes the marker over the ini
value (README, "Using the timeout marker": the order is the ini ``timeout``, ``PYTEST_TIMEOUT``,
``--timeout``, then the marker).

Why a stuck test must end in minutes, not many: the ``signal`` method fails the test where it stands and
the worker goes on, so the run finishes and the report names the test
(https://github.com/pytest-dev/pytest-timeout).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import pytest


if TYPE_CHECKING:
    from collections.abc import Sequence

LONG_BUDGET_S = 400
LONG_BUDGET_MARKERS = frozenset({'db', 'live', 'families', 'native', 'differential', 'gpu'})
TESTS = Path(__file__).resolve().parents[1]
LONG_BUDGET_FOLDERS = (TESTS / 'installer', TESTS / 'export')


@cache
def _in_long_folder(path: Path) -> bool:
    return any(folder in path.parents for folder in LONG_BUDGET_FOLDERS)


def _long_budget(item: pytest.Item) -> bool:
    return _in_long_folder(item.path) or bool(
        LONG_BUDGET_MARKERS & {mark.name for mark in item.iter_markers()}
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: Sequence[pytest.Item]) -> None:
    # a marker beats `--timeout`: a run that asks for more (the round) gets it for the marked tiers too
    budget = max(LONG_BUDGET_S, config.getoption('timeout') or 0)
    for item in items:
        if item.get_closest_marker('timeout') is None and _long_budget(item):
            item.add_marker(pytest.mark.timeout(budget))
