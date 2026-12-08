"""One caller of the app: a cookie jar, an allowed ``Origin``, bounded calls (lane EK13)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx


if TYPE_CHECKING:
    from collections.abc import Mapping

TIMEOUT_S = 30.0
_UNSET: Any = object()


@dataclass(frozen=True)
class Reply:
    status: int
    headers: httpx.Headers
    text: str

    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except ValueError:
            return None

    @property
    def error(self) -> str | None:
        """The ``detail.error`` code of a refusal (``{"detail": {"error": code}}``), else ``None``."""
        body = self.json()
        detail = body.get('detail') if isinstance(body, dict) else None
        return detail.get('error') if isinstance(detail, dict) else None

    @property
    def code(self) -> str | None:
        """The top-level ``code`` of a JSON answer that is not a refusal of the app (the front's own 404)."""
        body = self.json()
        code = body.get('code') if isinstance(body, dict) else None
        return code if isinstance(code, str) else None

    @property
    def set_cookies(self) -> list[str]:
        return self.headers.get_list('set-cookie')


class Client:
    """``base_url`` is the origin people use. ``origin`` is sent on every unsafe call unless a call names its own
    (``origin=None`` sends none). ``verify=False`` is for the gate's own test certificate only."""

    def __init__(
        self,
        base_url: str,
        *,
        origin: str | None = None,
        verify: bool | str = True,
        transport: httpx.BaseTransport | None = None,
        timeout: float = TIMEOUT_S,
    ) -> None:
        self.base_url = base_url
        self.origin = origin
        self._verify = verify
        self._transport = transport
        self._timeout = timeout
        self._http = httpx.Client(
            base_url=base_url,
            verify=verify,
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
        )

    def send(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        origin: Any = _UNSET,
        key: str | None = None,
        **kwargs: Any,
    ) -> Reply:
        sent = dict(headers or {})
        used = self.origin if origin is _UNSET else origin
        if used is not None and method not in ('GET', 'HEAD'):
            sent.setdefault('Origin', used)
        request = self._http.build_request(method, path, json=json, headers=sent, **kwargs)
        if key:
            # one credential per call: the product answers 400 two_credentials to a cookie and a bearer together
            request.headers.pop('cookie', None)
            request.headers['Authorization'] = f'Bearer {key}'
        response = self._http.send(request)
        return Reply(response.status_code, response.headers, response.text)

    def stream_text(
        self, path: str, seconds: float, headers: Mapping[str, str] | None = None
    ) -> str:
        """What a server-sent stream carries in ``seconds`` (the read ends at the bound, never hangs)."""
        chunks: list[str] = []
        try:
            with self._http.stream(
                'GET', path, headers=headers, timeout=httpx.Timeout(10.0, read=seconds)
            ) as response:
                chunks.extend(response.iter_text())
        except httpx.ReadTimeout:
            pass
        return ''.join(chunks)

    def cookie(self, name: str) -> str | None:
        return self._http.cookies.get(name)

    def anonymous(self) -> Client:
        """A second caller of the same app with an empty cookie jar (a script, a page on another site)."""
        return Client(
            self.base_url,
            origin=self.origin,
            verify=self._verify,
            transport=self._transport,
            timeout=self._timeout,
        )

    def close(self) -> None:
        self._http.close()
