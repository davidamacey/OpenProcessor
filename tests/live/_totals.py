"""A list's count has a 50 ms budget (``src.domain.list_totals``); on a loaded host it can miss it and the
API answers ``total_unknown`` with a total of 0, as designed. A test about the total asks again."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

import httpx


def _load_busy_reads() -> Any:
    """``frontend/e2e/fixtures/busy_reads.py``, the one rule for an unknown total, loaded by path."""
    path = Path(__file__).resolve().parents[2] / 'frontend' / 'e2e' / 'fixtures' / 'busy_reads.py'
    spec = importlib.util.spec_from_file_location('busy_reads', path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_busy_reads = _load_busy_reads()
# Asks in all before the unknown answer is handed to the test, which then fails on it.
ASKS: int = _busy_reads.TOTAL_ASKS


def _total_is_unknown(response: httpx.Response) -> bool:
    if response.status_code != 200 or 'json' not in response.headers.get('content-type', ''):
        return False
    return bool(_busy_reads.total_is_unknown(response.json()))


class KnownTotalsClient(httpx.Client):
    """``httpx.Client`` whose GET of a list is repeated while the list's total is unknown."""

    def __init__(self, *args: Any, wait_s: float = _busy_reads.TOTAL_WAIT_S, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._wait_s = wait_s

    def get(self, url: Any, **kwargs: Any) -> httpx.Response:
        response = super().get(url, **kwargs)
        for _ in range(ASKS - 1):
            if not _total_is_unknown(response):
                break
            time.sleep(self._wait_s)
            response = super().get(url, **kwargs)
        return response
