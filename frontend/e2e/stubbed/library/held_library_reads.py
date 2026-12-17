"""Hold API reads and let them go later, so a test can look at a loading screen and then at the
loaded one in one page. Only requests under the API prefix are held (never the page's own address)."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


class HeldReads:
    def __init__(self, stub: Any, path_regex: str) -> None:
        self._pattern = re.compile(path_regex)
        self._held: list[Any] = []
        self._answer: tuple[int, str] | None = None
        self._released = False
        stub.page.route(f'**{stub.api_prefix}/**', self._handle)

    def _handle(self, route: Any) -> None:
        if not self._pattern.search(urlparse(route.request.url).path) or self._released:
            route.fallback()
        elif self._answer:
            route.fulfill(
                status=self._answer[0], content_type='application/json', body=self._answer[1]
            )
        else:
            self._held.append(route)

    def fail(self, status: int, body: str) -> None:
        """Answers what is held, and every read after it, with an error."""
        self._answer = (status, body)
        for route in self._held:
            route.fulfill(status=status, content_type='application/json', body=body)
        self._held.clear()

    def release(self) -> None:
        """Lets what is held, and every read after it, through to the stub."""
        self._released = True
        for route in self._held:
            route.fallback()
        self._held.clear()
