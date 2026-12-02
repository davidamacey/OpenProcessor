"""One caller of the front: its own cookies, bounded calls, answers that never raise on a status (lane EK15).

Cookies are kept by hand (``http.cookies``), not by ``httpx``'s jar: the link cookie is ``__Host-`` and
``Secure``, and a jar drops a ``Secure`` cookie sent over the ``http`` address of a loopback gate stack, which
would hide the very behaviour the rows judge.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from typing import TYPE_CHECKING, Any

import httpx


if TYPE_CHECKING:
    from collections.abc import Mapping

TIMEOUT_S = 30.0
UNSAFE = frozenset({'POST', 'PUT', 'PATCH', 'DELETE'})


@dataclass(frozen=True)
class Answer:
    status: int
    headers: httpx.Headers
    body: bytes
    elapsed_ms: float = 0.0

    @property
    def text(self) -> str:
        return self.body.decode('utf-8', 'replace')

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except ValueError:
            return None

    @property
    def code(self) -> str | None:
        """The ``detail.error`` code of a refusal (``{"detail": {"error": code}}``), else ``None``."""
        body = self.json()
        detail = body.get('detail') if isinstance(body, dict) else None
        return detail.get('error') if isinstance(detail, dict) else None

    def pick(self, *names: str) -> Any:
        """The first of ``names`` found at the top of the body or one level down (a wire name read tolerantly)."""
        body = self.json()
        for level in (
            (body, *(v for v in body.values() if isinstance(v, dict)))
            if isinstance(body, dict)
            else ()
        ):
            for name in names:
                if name in level:
                    return level[name]
        return None


@dataclass
class Caller:
    """A person, a visitor or nobody: a cookie jar and fixed headers on every call."""

    name: str
    base_url: str
    origin: str
    cookies: dict[str, str] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    verify: bool | str = True
    transport: httpx.BaseTransport | None = None
    _http: httpx.Client | None = None

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                base_url=self.base_url, verify=self.verify, transport=self.transport,
                timeout=TIMEOUT_S, follow_redirects=False,
            )  # fmt: skip
        return self._http

    def send(
        self, method: str, path: str, *, json: Any = None, headers: Mapping[str, str] | None = None,
        content: bytes | None = None, files: Any = None, data: Any = None, timeout: float | None = None,
    ) -> Answer:  # fmt: skip
        sent = {**self.headers, **(headers or {})}
        if method in UNSAFE:
            sent.setdefault('Origin', self.origin)
            sent.setdefault('Sec-Fetch-Site', 'same-origin')
        if self.cookies:
            sent['Cookie'] = '; '.join(f'{k}={v}' for k, v in self.cookies.items())
        began = time.perf_counter()
        r = self._client().request(
            method, path, json=json, headers=sent, content=content, files=files, data=data,
            timeout=timeout or TIMEOUT_S,
        )  # fmt: skip
        elapsed = (time.perf_counter() - began) * 1000
        self._keep(r)
        return Answer(r.status_code, r.headers, r.content, elapsed)

    def _keep(self, r: httpx.Response) -> None:
        for line in r.headers.get_list('set-cookie'):
            jar: SimpleCookie = SimpleCookie()
            jar.load(line)
            for name, morsel in jar.items():
                if morsel.value:
                    self.cookies[name] = morsel.value
                else:
                    self.cookies.pop(name, None)  # a cleared cookie

    def clone(self, name: str) -> Caller:
        """The same front with an empty jar (another person, another visitor)."""
        return Caller(
            name, self.base_url, self.origin, {}, dict(self.headers), self.verify, self.transport
        )

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None


def spoofed(address: str) -> dict[str, str]:
    """A visitor-written ``X-Forwarded-For``: the rows prove it changes nothing."""
    return {'X-Forwarded-For': address}
