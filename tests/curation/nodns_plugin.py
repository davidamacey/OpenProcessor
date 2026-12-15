"""pytest plugin for the DNS-failing run of the selection-path tests: runs every test of the session once per
mode, with ``socket.getaddrinfo`` raising (``gaierror``) or returning nothing (``empty``), and reports the most
sleep any one test asked for in each mode (``MAX_SLEEP_S <mode> <seconds>``). One process covers both modes:
the whole tests/ configuration loads once, not once per mode. A retry loop against an unreachable address
backs off by sleeping; the requested time is the same on a quiet and a loaded host, which a measured
duration is not."""

import asyncio
import socket
import time

import pytest


MODES = ('gaierror', 'empty')
current = {'mode': MODES[0]}
asked = {'now': 0.0}
most = dict.fromkeys(MODES, 0.0)


def _fail(*a, **k):
    if current['mode'] == 'empty':
        return []
    raise socket.gaierror(-2, 'Name or service not known')


socket.getaddrinfo = _fail

_sleep = time.sleep
_async_sleep = asyncio.sleep


def _counted_sleep(seconds):
    asked['now'] += seconds
    return _sleep(seconds)


async def _counted_async_sleep(delay, *a, **k):
    asked['now'] += delay
    return await _async_sleep(delay, *a, **k)


time.sleep = _counted_sleep
asyncio.sleep = _counted_async_sleep


@pytest.fixture(autouse=True, params=MODES)
def _dns_mode_and_sleep(request):
    current['mode'] = request.param
    asked['now'] = 0.0
    yield
    most[request.param] = max(most[request.param], asked['now'])


def pytest_terminal_summary(terminalreporter):
    for name in MODES:
        terminalreporter.write_line(f'MAX_SLEEP_S {name} {most[name]:.2f}')
