"""The calls OpenTranscribe promises to other applications, and the check that a request is one of them.

A dated copy (28 Dec 2026) of ``OUTSIDE_ROUTES`` in OpenTranscribe's
``backend/tests/fixtures/outside_caller_contract.py``, which that project changes only together with a line for
integrators in its changelog. ``_fake_opentranscribe`` refuses every request this table does not hold, so a client
that calls another route, or sends another field, fails here and not first against a real server.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import parse_qs


if TYPE_CHECKING:
    import httpx


@dataclass(frozen=True)
class OutsideRoute:
    """One route: what a caller may send."""

    method: str
    path: str
    sends: frozenset[str] = frozenset()
    query: frozenset[str] = frozenset()


_FILE = '/api/files/{file_uuid}'

OUTSIDE_ROUTES: tuple[OutsideRoute, ...] = (
    OutsideRoute('GET', '/health/ready'),
    OutsideRoute('POST', '/api/auth/token', sends=frozenset({'username', 'password'})),
    OutsideRoute(
        'POST',
        '/api/files/prepare',
        sends=frozenset({'filename', 'file_size', 'content_type', 'file_hash', 'tag_names'}),
    ),
    OutsideRoute('POST', '/api/files', sends=frozenset({'file'})),
    OutsideRoute('GET', _FILE, query=frozenset({'segment_limit'})),
    OutsideRoute('GET', f'{_FILE}/captions', query=frozenset({'speaker_placeholder'})),
    OutsideRoute('DELETE', _FILE),
    OutsideRoute('DELETE', f'{_FILE}/purge'),
)


def _sent_fields(request: httpx.Request) -> set[str]:
    body = request.read()
    if not body:
        return set()
    kind = request.headers.get('content-type', '')
    if kind.startswith('multipart/form-data'):
        return {name.decode() for name in re.findall(rb'form-data; name="([^"]+)"', body)}
    if kind.startswith('application/x-www-form-urlencoded'):
        return set(parse_qs(body.decode(), keep_blank_values=True))
    return set(json.loads(body))


def breach(request: httpx.Request) -> str | None:
    """Why ``request`` is outside the promised calls; ``None`` when it is one of them."""
    path = request.url.path
    for route in OUTSIDE_ROUTES:
        pattern = re.escape(route.path).replace(re.escape('{file_uuid}'), '[0-9a-f-]{36}')
        if request.method != route.method or not re.fullmatch(pattern, path):
            continue
        if extra := set(request.url.params) - route.query:
            return f'{route.method} {route.path} has no promised query {sorted(extra)}'
        if extra := _sent_fields(request) - route.sends:
            return f'{route.method} {route.path} has no promised field {sorted(extra)}'
        return None
    return f'{request.method} {path} is not a call OpenTranscribe promises to other applications'
