"""pytest plugin for the DNS-failing run of the selection-path tests: makes
``socket.getaddrinfo`` raise (NODNS=gaierror) or return nothing (NODNS=empty), and reports the most
sleep any one test asked for (``MAX_SLEEP_S <seconds>``). A retry loop against an unreachable address
backs off by sleeping; the requested time is the same on a quiet and a loaded host, which a measured
duration is not."""

import asyncio
import os
import socket
import time

import pytest


mode = os.environ.get('NODNS', 'gaierror')
asked = {'now': 0.0, 'most': 0.0}


def _fail(*a, **k):
    if mode == 'empty':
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


@pytest.fixture(autouse=True)
def _count_sleep():
    asked['now'] = 0.0
    yield
    asked['most'] = max(asked['most'], asked['now'])


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f'MAX_SLEEP_S {asked["most"]:.2f}')
