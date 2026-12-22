"""The address and the scheme of the person behind a request: the one place Python reads them.

``api-py`` is reached only by the product's own front (``api``, behind Cropwright's nginx), which
forwards the person's address and scheme in ``X-Forwarded-For`` and ``X-Forwarded-Proto`` (L-FR;
nginx replaces the header, so a client's own never arrives). uvicorn's ``--forwarded-allow-ips``
takes IP literals and CIDR ranges, never a service name, and ``*`` makes it believe any peer
(``accounts_libraries.md`` section 16), so the process runs with ``--no-proxy-headers`` and this
module decides: the headers count only when the peer is one of :data:`TRUSTED_FRONTS`, a fixed
list of the product's own services, resolved through Docker's DNS and refreshed every
:data:`RESOLVE_TTL` seconds. On the home layout the front runs in this container and calls
127.0.0.1, so loopback counts too: nothing outside the container can connect from there
(``tests/compose/test_home_overlay.py`` keeps the port unpublished and the network unshared).
``OP_TRUSTED_PROXIES`` is the operator's proxies in front of Cropwright;
it feeds nginx only and never reaches this rule (chapter 13 change note of 1 December). Every
limiter key, audit row and session address uses :func:`client_address`.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from typing import TYPE_CHECKING, Final

import anyio.to_thread

from src.config.footprint import layout


if TYPE_CHECKING:
    from fastapi import Request


TRUSTED_FRONTS: Final[tuple[str, ...]] = ('api', 'cropwright')
LOOPBACK: Final = frozenset({'127.0.0.1', '::1'})
RESOLVE_TTL: Final = 30.0
RESOLVE_PORT: Final = 8000


class _Resolved:
    """The last DNS answer and when it was taken (a value with a time to live, not shared truth)."""

    at: float = -RESOLVE_TTL
    addresses: frozenset[str] = frozenset()


_RESOLVED = _Resolved()


def _resolve(names: tuple[str, ...]) -> frozenset[str]:
    addresses: set[str] = set(LOOPBACK) if layout() == 'home' else set()
    for name in names:
        try:
            infos = socket.getaddrinfo(name, RESOLVE_PORT, proto=socket.IPPROTO_TCP)
        except OSError:
            continue  # not a compose network (a developer's host): no front, headers never believed
        addresses.update(str(info[4][0]) for info in infos)
    return frozenset(addresses)


async def refresh_trusted_fronts(now: float | None = None) -> None:
    """Resolve :data:`TRUSTED_FRONTS` when the last answer is older than :data:`RESOLVE_TTL`.

    The lookup is a blocking call, so it runs in a worker thread; ``authenticate`` awaits this
    before the request reads :func:`client_address`.
    """
    moment = time.monotonic() if now is None else now
    if moment - _RESOLVED.at < RESOLVE_TTL:
        return
    _RESOLVED.addresses = await anyio.to_thread.run_sync(_resolve, TRUSTED_FRONTS)
    _RESOLVED.at = moment


def trusted_front_addresses() -> frozenset[str]:
    """The addresses :data:`TRUSTED_FRONTS` resolved to at the last refresh."""
    return _RESOLVED.addresses


def _peer(request: Request) -> str | None:
    return request.client.host if request.client else None


def _from_front(request: Request) -> bool:
    return _peer(request) in trusted_front_addresses()


def client_address(request: Request) -> str | None:
    """The person's address: the one a trusted front forwarded (its right-most entry, which the
    front itself wrote), else the peer of the connection. ``None`` when the request has neither."""
    peer = _peer(request)
    if peer is not None and _from_front(request):
        forwarded = request.headers.get('x-forwarded-for', '')
        last = forwarded.rsplit(',', 1)[-1].strip().strip('[]')
        try:
            return str(ipaddress.ip_address(last))
        except ValueError:
            return peer
    return peer


def request_scheme(request: Request) -> str:
    """``https`` or ``http``: the scheme the person used, which a trusted front forwards in
    ``X-Forwarded-Proto`` (its right-most entry); else the scheme of the connection itself."""
    if _from_front(request):
        forwarded = request.headers.get('x-forwarded-proto', '').rsplit(',', 1)[-1].strip().lower()
        if forwarded in ('http', 'https'):
            return forwarded
    return request.url.scheme


def request_is_https(request: Request) -> bool:
    return request_scheme(request) == 'https'
