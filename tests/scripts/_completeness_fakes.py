"""A recorded-route stand-in for the project's API, shared by the chapter 9 kit tests (lane EK9)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qsl, urlsplit


Handler = Callable[..., Any]


class FakeApi:
    """``get`` / ``post`` / ``put`` / ``patch`` answered by handlers registered per route template.

    A template such as ``/library/photos/{id}`` matches one path segment per ``{name}``; the handler gets the
    query parameters or the body first and the path parts as keywords. Every call is kept in ``calls``.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self._routes: list[tuple[str, re.Pattern[str], Handler]] = []

    def on(self, method: str, template: str, handler: Handler) -> None:
        pattern = re.sub(r'\\\{(\w+)\\\}', r'(?P<\1>[^/]+)', re.escape(template))
        self._routes.append((method, re.compile(pattern), handler))

    def _call(self, method: str, path: str, payload: Any) -> Any:
        parts = urlsplit(path)
        if parts.query:  # a query written into the URL joins the parameters
            path, payload = parts.path, {**dict(parse_qsl(parts.query)), **(payload or {})}
        self.calls.append((method, path, payload))
        for verb, pattern, handler in self._routes:
            found = pattern.fullmatch(path)
            if verb == method and found:
                return handler(payload, **found.groupdict())
        raise AssertionError(f'no handler for {method} {path}')

    def get(self, path: str, **params: Any) -> Any:
        return self._call('GET', path, params)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        return self._call('POST', path, body)

    def put(self, path: str, body: dict[str, Any]) -> Any:
        return self._call('PUT', path, body)

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        return self._call('PATCH', path, body)

    def paths(self, method: str) -> list[str]:
        return [p for m, p, _ in self.calls if m == method]
