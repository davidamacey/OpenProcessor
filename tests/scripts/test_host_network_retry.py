"""The route sweep loads a page again, a bounded number of times, when only the host's network changed."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


_SPEC = importlib.util.spec_from_file_location(
    'host_network', Path(__file__).resolve().parents[2] / 'frontend/e2e/fixtures/host_network.py'
)
assert _SPEC is not None
assert _SPEC.loader is not None
host_network = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(host_network)

CHANGED = 'GET https://app/events net::ERR_NETWORK_CHANGED'
REFUSED = 'GET https://app/items net::ERR_CONNECTION_REFUSED'


def run(*visits: list[str]) -> int:
    """Visit a page whose n-th load records ``visits[n]`` as failed requests; how often it was loaded."""
    failed: list[str] = []
    loads: list[int] = []

    def visit() -> None:
        failed.extend(visits[len(loads)])
        loads.append(1)
        assert failed == [], failed

    host_network.visit_again_after_a_network_change(visit, failed, failed.clear)
    return len(loads)


def test_a_clean_page_is_loaded_once() -> None:
    assert run([]) == 1


def test_a_network_change_is_loaded_again_and_passes_when_clean() -> None:
    assert run([CHANGED, CHANGED], []) == 2


@pytest.mark.parametrize('failures', [[REFUSED], [CHANGED, REFUSED]])
def test_any_other_failed_request_fails_at_once(failures: list[str]) -> None:
    with pytest.raises(AssertionError):
        run(failures, [])


def test_a_second_network_change_is_waited_out() -> None:
    assert run([CHANGED], [CHANGED], []) == 3


def test_a_network_that_never_settles_fails() -> None:
    with pytest.raises(AssertionError):
        run(*[[CHANGED]] * host_network.MAX_VISITS)


def test_a_failure_with_no_failed_request_is_not_retried() -> None:
    def visit() -> None:
        raise AssertionError('broken picture')

    with pytest.raises(AssertionError, match='broken picture'):
        host_network.visit_again_after_a_network_change(
            visit, [], lambda: pytest.fail('loaded again')
        )
