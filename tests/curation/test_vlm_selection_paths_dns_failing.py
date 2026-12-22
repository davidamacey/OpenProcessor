"""Every test of ``test_vlm_selection_paths.py`` again with DNS failing: ``socket.getaddrinfo`` raises
(``gaierror``) or answers nothing (``empty``). A refusal is a status, never a retry loop against an address that
cannot be reached.

The bound is on the sleep a test asked for, not on its wall time: a retry loop backs off by sleeping, and the
requested time does not stretch on a loaded host. The tests run here, in the suite's own process: a pytest of
their own spent a minute of CPU loading the app and the whole ``tests/`` configuration a second time."""

from __future__ import annotations

import asyncio
import socket
import time
from typing import TYPE_CHECKING, Any

import pytest

from curation import test_vlm_selection_paths as paths


if TYPE_CHECKING:
    from collections.abc import Iterator

SLEEP_BUDGET_S = (
    10.0  # the most sleep one test asks for (3 s today); a retry loop backs off for longer
)

rebound = paths.rebound
globals().update({name: test for name, test in vars(paths).items() if name.startswith('test_')})


@pytest.fixture(autouse=True, params=['gaierror', 'empty'])
def _dns_fails(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    asked: list[float] = []
    sleep, async_sleep = time.sleep, asyncio.sleep

    def getaddrinfo(*_args: Any, **_kwargs: Any) -> list[Any]:
        if request.param == 'empty':
            return []
        raise socket.gaierror(-2, 'Name or service not known')

    def counted_sleep(seconds: float) -> None:
        asked.append(seconds)
        sleep(seconds)

    async def counted_async_sleep(delay: float, *args: Any, **kwargs: Any) -> Any:
        asked.append(delay)
        return await async_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(socket, 'getaddrinfo', getaddrinfo)
    monkeypatch.setattr(time, 'sleep', counted_sleep)
    monkeypatch.setattr(asyncio, 'sleep', counted_async_sleep)
    yield
    assert sum(asked) < SLEEP_BUDGET_S, f'{request.param}: {asked}'


def test_every_selection_path_test_runs_with_dns_failing() -> None:
    names = {name for name in vars(paths) if name.startswith('test_')}
    assert 'test_activate_refuses' in names
    assert names <= set(globals())
    try:
        answer = socket.getaddrinfo('vlm.example', 80)
    except socket.gaierror:
        answer = []
    assert answer == []
