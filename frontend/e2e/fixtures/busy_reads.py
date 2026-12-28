"""What a server answers when it cannot answer yet, and how a test client asks again.

A busy server refuses a read with 503 and ``Retry-After``, which the app asks again by itself.

Such an answer is no finding when the same address is answered later; one that stays refused is. The plain
HTTP calls of the live tools wait it out the same way (:func:`urlopen_waiting`, :func:`read_response`), a
bounded time. Standard library only: tools outside the frontend's virtual environment load it by path.

A list's count has a 50 ms budget (``src.domain.list_totals``); on a loaded host it can miss it, and the API
answers ``total_unknown`` with a total of 0, as designed. That 0 is no count (:func:`known_total`).
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any


# How long one call waits, in all, for a server that says to ask again.
BUSY_WAIT_S = 60.0
# A served wait of 0 is still a wait: the next ask must not spin.
MIN_WAIT_S = 0.1
# Asks in all for a list's total, and the pause between them.
TOTAL_ASKS = 40
TOTAL_WAIT_S = 0.5


def retry_after_s(status: int, headers: Any) -> float | None:
    """The seconds a 503 asks the reader to wait; None for any other answer, or a 503 that names no wait."""
    if status != 503:
        return None
    for name, value in headers.items():
        if name.lower() == 'retry-after' and value.strip().isdigit():
            return max(float(value), MIN_WAIT_S)
    return None


def total_is_unknown(body: Any) -> bool:
    """Whether a list answered without counting: its ``total`` of 0 then says nothing."""
    return isinstance(body, dict) and body.get('total_unknown') is True


def known_total(fetch: Callable[[], Any]) -> Any:
    """The body ``fetch()`` answers, fetched again while its list's total is unknown; an ``AssertionError``
    when it still is after ``TOTAL_ASKS``, so no caller reads "not counted" as none."""
    for ask in range(TOTAL_ASKS):
        if ask:
            time.sleep(TOTAL_WAIT_S)
        body = fetch()
        if not total_is_unknown(body):
            return body
    msg = f'the total is still unknown after {TOTAL_ASKS} asks: {body}'
    raise AssertionError(msg)


def _ask_again(
    send: Callable[[], Any], wait_of: Callable[[Any], float | None], wait_s: float
) -> Any:
    """``send()`` again while ``wait_of`` names a wait that ends within ``wait_s``; the last answer."""
    deadline = time.monotonic() + wait_s
    while True:
        answer = send()
        wait = wait_of(answer)
        if wait is None or time.monotonic() + wait > deadline:
            return answer
        time.sleep(wait)


def urlopen_waiting(
    request: urllib.request.Request, *, timeout: float, wait_s: float = BUSY_WAIT_S
) -> Any:
    """``urllib.request.urlopen``, sent again while the server answers 503 with ``Retry-After``; a refusal
    that outlasts ``wait_s`` is raised as urllib raises it. For reads, and for a write the API refuses
    whole (an ingest upload refused with 503 has stored nothing that a second upload counts twice)."""

    def send() -> Any:
        try:
            return urllib.request.urlopen(request, timeout=timeout)  # the caller's own deployment
        except urllib.error.HTTPError as refusal:
            return refusal

    def wait_of(answer: Any) -> float | None:
        if not isinstance(answer, urllib.error.HTTPError):
            return None
        return retry_after_s(answer.code, answer.headers)

    answer = _ask_again(send, wait_of, wait_s)
    if isinstance(answer, urllib.error.HTTPError):
        raise answer
    return answer


def read_response(get: Callable[[str], Any], url: str, *, wait_s: float = BUSY_WAIT_S) -> Any:
    """``get(url)`` of Playwright's ``APIRequestContext``, asked again while it is refused as busy."""

    def wait_of(response: Any) -> float | None:
        if response.status != 503:
            return None
        return retry_after_s(response.status, response.headers)

    return _ask_again(lambda: get(url), wait_of, wait_s)


class BusyReads:
    """The reads a busy server has refused and not yet answered."""

    def __init__(self) -> None:
        self._open: dict[str, tuple[str, str, int]] = {}

    def refused(
        self, method: str, url: str, path: str, status: int, headers: dict[str, str]
    ) -> bool:
        """Record a busy answer to a read; whether this response was one."""
        if method != 'GET' or status != 503 or 'retry-after' not in headers:
            return False
        self._open[url] = (method, path, status)
        return True

    def answered(self, url: str) -> None:
        self._open.pop(url, None)

    def unanswered(self) -> list[tuple[str, str, int]]:
        return list(self._open.values())

    def clear(self) -> None:
        self._open.clear()
