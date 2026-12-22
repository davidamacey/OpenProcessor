"""The person's API key on an httpx client, sent to the API's address only.

`api_auth.headers_for` gives the header; a client made with `headers=` would send it to every host the
script reads with that client (frame engine, the metrics ports). `api_only` is an httpx auth (the documented
"custom authentication scheme": an `httpx.Auth` with `auth_flow`) that adds the header to a request whose
scheme, host and port are the API's, so a script scrapes the frame engine and the metrics with the same client and
the key goes to the API alone. It keeps `api_auth`'s refusal of a plain `http://` LAN address.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from scripts.lib import api_auth


if TYPE_CHECKING:
    import argparse
    from collections.abc import Generator, Mapping

_DEFAULT_PORTS = {'http': 80, 'https': 443}


def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
    return url.scheme, url.host, url.port or _DEFAULT_PORTS.get(url.scheme)


class ApiOnlyAuth(httpx.Auth):
    """Adds `headers` to a request to the origin of `base_url` and to no other."""

    def __init__(self, base_url: str, headers: Mapping[str, str]) -> None:
        self._origin = _origin(httpx.URL(base_url))
        self._headers = dict(headers)

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        if _origin(request.url) == self._origin:
            request.headers.update(self._headers)
        yield request


def api_only(
    base_url: str,
    args: argparse.Namespace | None = None,
    environ: Mapping[str, str] | None = None,
) -> ApiOnlyAuth:
    """The `auth=` of a script's client: the key from `args` or the environment, for `base_url` only."""
    return ApiOnlyAuth(base_url, api_auth.headers_for(base_url, args, environ))
