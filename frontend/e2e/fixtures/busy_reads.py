"""A busy server's answer to a read: 503 with ``Retry-After``, which the app asks again by itself.

Such an answer is no finding when the same address is answered later; one that stays refused is.
"""

from __future__ import annotations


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
