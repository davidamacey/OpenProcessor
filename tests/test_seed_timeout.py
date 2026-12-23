"""The seed setup budget: pytest-timeout's timer is set again with the longer limit for the block and the
test's own timer after it (``tests/fixtures/seed_timeout.py``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fixtures import seed_timeout
from fixtures.seed_policy import BUILD_STALE, LOCK_DEADLINE_S, SEED_SETUP_TIMEOUT_S
from pytest_timeout import Settings

from tests.native import engines


if TYPE_CHECKING:
    from pathlib import Path


class _Relay:
    """pluggy's call of each hook: this module's watcher first (``tryfirst``), then pytest-timeout's, recorded."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float | None]] = []

    def pytest_timeout_set_timer(self, item: Any, settings: Any) -> None:
        seed_timeout.pytest_timeout_set_timer(item=item, settings=settings)
        self.calls.append(('set', settings.timeout))

    def pytest_timeout_cancel_timer(self, item: Any) -> None:
        seed_timeout.pytest_timeout_cancel_timer(item=item)
        self.calls.append(('cancel', None))


def _item() -> tuple[Any, _Relay]:
    relay = _Relay()
    return SimpleNamespace(config=SimpleNamespace(pluginmanager=SimpleNamespace(hook=relay))), relay


@pytest.fixture(autouse=True)
def _no_running_test() -> Any:
    yield
    seed_timeout._RUNNING.item = seed_timeout._RUNNING.settings = None


def _settings(timeout: float) -> Settings:
    return Settings(
        timeout=timeout, method='signal', func_only=False, disable_debugger_detection=False
    )


def test_the_block_runs_under_the_seed_limit_and_the_test_gets_its_own_timer_back() -> None:
    item, relay = _item()
    relay.pytest_timeout_set_timer(item=item, settings=_settings(400))
    with seed_timeout.seed_setup_budget():
        assert relay.calls[1:] == [('cancel', None), ('set', SEED_SETUP_TIMEOUT_S)]
    assert relay.calls[3:] == [('cancel', None), ('set', 400)]
    assert seed_timeout._RUNNING.settings.timeout == 400  # the watcher kept the test's own settings


def test_a_compile_runs_under_its_own_limit_which_ends_before_the_timer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cargo build in a fixture took more than 400 s on a loaded host and failed six tests of the native tier."""
    item, relay = _item()
    relay.pytest_timeout_set_timer(item=item, settings=_settings(400))
    during: list[tuple[float, float]] = []

    def run(_argv: list[str], **options: Any) -> Any:
        during.append((options['timeout'], relay.calls[-1][1] or 0))
        return SimpleNamespace(returncode=0)

    (tmp_path / 'release').mkdir()
    (tmp_path / 'release' / 'op-print').touch()
    monkeypatch.setattr(engines, 'TARGET', tmp_path)
    monkeypatch.setattr(engines.shutil, 'which', lambda _name: '/bin/true')
    monkeypatch.setattr(engines.subprocess, 'run', run)
    assert engines.build_binary('op_print', 'op-print') == tmp_path / 'release' / 'op-print'
    ((compile_limit, timer),) = during
    assert 400 < compile_limit < timer
    assert relay.calls[-1] == ('set', 400)


def test_the_test_gets_its_timer_back_when_the_build_fails() -> None:
    item, relay = _item()
    relay.pytest_timeout_set_timer(item=item, settings=_settings(400))
    with pytest.raises(RuntimeError), seed_timeout.seed_setup_budget():
        raise RuntimeError
    assert relay.calls[-2:] == [('cancel', None), ('set', 400)]


def test_without_a_running_timer_the_block_runs_as_it_is() -> None:
    item, relay = _item()
    relay.pytest_timeout_set_timer(item=item, settings=_settings(400))
    relay.pytest_timeout_cancel_timer(item=item)  # the test ended
    with seed_timeout.seed_setup_budget():
        pass
    assert relay.calls == [('set', 400), ('cancel', None)]


def test_a_longer_limit_of_the_test_is_kept() -> None:
    item, relay = _item()
    relay.pytest_timeout_set_timer(item=item, settings=_settings(SEED_SETUP_TIMEOUT_S * 2))
    with seed_timeout.seed_setup_budget():
        pass
    assert relay.calls == [('set', SEED_SETUP_TIMEOUT_S * 2)]


def test_the_limits_nest() -> None:
    """A wait on a peer's build ends with a named error before the setup limit, and the sweep never takes a
    build that is still within it."""
    assert LOCK_DEADLINE_S < SEED_SETUP_TIMEOUT_S < BUILD_STALE.total_seconds()
