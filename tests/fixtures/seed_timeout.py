"""pytest-timeout's limit while a module's seed is looked up, built and copied (plan
``docs/design/db_test_speed_plan.md``, 5.3).

A test's timer (``timeout`` in ``pyproject.toml``, 400 s) runs over its setup, call and teardown. The first test
of a seeded module also builds the seed when the cache misses: a one-off that, at product size and with twelve
workers building on the seed server, ran past 400 s (153 setups in the round of 13 Dec). For that stretch the
timer is set again with ``seed_policy.SEED_SETUP_TIMEOUT_S`` through pytest-timeout's own hooks,
``pytest_timeout_cancel_timer`` and ``pytest_timeout_set_timer`` ("Interface for timeout plugins",
https://github.com/pytest-dev/pytest-timeout#plugin-hooks), and afterwards the test's own timer starts again in
full. A hang in a build still times out, at the longer limit.

The hook implementations only watch: they return nothing, so pytest-timeout's own (``trylast``) still sets and
cancels the timer. ``optionalhook``: without pytest-timeout installed they are not called and nothing changes.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.seed_policy import SEED_SETUP_TIMEOUT_S


if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager


@dataclass
class _Running:
    """The test whose timer is running in this process, and the settings pytest-timeout started it with."""

    item: Any = None
    settings: Any = None
    restarting: bool = False


_RUNNING = _Running()


@pytest.hookimpl(tryfirst=True, optionalhook=True)
def pytest_timeout_set_timer(item: Any, settings: Any) -> None:
    if not _RUNNING.restarting:
        _RUNNING.item, _RUNNING.settings = item, settings


@pytest.hookimpl(tryfirst=True, optionalhook=True)
def pytest_timeout_cancel_timer(item: Any) -> None:
    if not _RUNNING.restarting and item is _RUNNING.item:
        _RUNNING.item = _RUNNING.settings = None


def _restart(item: Any, settings: Any) -> None:
    hook = item.config.pluginmanager.hook
    _RUNNING.restarting = True
    try:
        hook.pytest_timeout_cancel_timer(item=item)
        hook.pytest_timeout_set_timer(item=item, settings=settings)
    finally:
        _RUNNING.restarting = False


@contextmanager
def setup_budget(limit_s: float) -> Iterator[None]:
    """Run the block under ``limit_s`` instead of the running test's timeout, then give the test
    its own timeout again. No timer running (a ``func_only`` timeout, or none): the block runs as it is."""
    item, settings = _RUNNING.item, _RUNNING.settings
    if item is None or settings is None or settings.timeout >= limit_s:
        yield
        return
    _restart(item, settings._replace(timeout=limit_s))
    try:
        yield
    finally:
        _restart(item, settings)


def seed_setup_budget() -> AbstractContextManager[None]:
    """:func:`setup_budget` at the limit of a seed build."""
    return setup_budget(SEED_SETUP_TIMEOUT_S)
