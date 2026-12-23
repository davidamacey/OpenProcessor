"""A list's count has a 50 ms budget (``src.domain.list_totals``); on a loaded host it can miss it and the
API answers ``total_unknown`` with a total of 0, as designed. A test about the total asks again."""

from __future__ import annotations

import time
from typing import Any

import httpx


# Asks in all before the unknown answer is handed to the test, which then fails on it.
ASKS = 40


def _total_is_unknown(response: httpx.Response) -> bool:
    if response.status_code != 200 or 'json' not in response.headers.get('content-type', ''):
        return False
    body = response.json()
    return isinstance(body, dict) and body.get('total_unknown') is True


class KnownTotalsClient(httpx.Client):
    """``httpx.Client`` whose GET of a list is repeated while the list's total is unknown."""

    def __init__(self, *args: Any, wait_s: float = 0.5, **kwargs: Any) -> None:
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
