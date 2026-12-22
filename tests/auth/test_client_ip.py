"""The address of the person: believed only from the product's own front, never from any peer."""

from __future__ import annotations

import socket

import pytest
from starlette.requests import Request

from src.core import client_ip


FRONT = '172.18.0.5'
STRANGER = '172.18.0.99'
RESOLVE = client_ip._resolve


def _request(peer: str | None, headers: dict[str, str]) -> Request:
    scope = {
        'type': 'http',
        'method': 'GET',
        'path': '/',
        'headers': [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        'client': None if peer is None else (peer, 4711),
    }
    return Request(scope)


@pytest.fixture(autouse=True)
def _front_is_resolved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_ip._RESOLVED, 'addresses', frozenset({FRONT}))


def test_a_trusted_front_gives_the_forwarded_address() -> None:
    request = _request(FRONT, {'X-Forwarded-For': '198.51.100.7'})
    assert client_ip.client_address(request) == '198.51.100.7'


def test_the_right_most_entry_is_the_one_the_front_wrote() -> None:
    request = _request(FRONT, {'X-Forwarded-For': '6.6.6.6, 198.51.100.7'})
    assert client_ip.client_address(request) == '198.51.100.7'


def test_a_forged_header_from_any_other_container_is_ignored() -> None:
    request = _request(STRANGER, {'X-Forwarded-For': '6.6.6.6'})
    assert client_ip.client_address(request) == STRANGER


def test_a_header_that_is_not_an_address_falls_back_to_the_peer() -> None:
    request = _request(FRONT, {'X-Forwarded-For': 'not an address'})
    assert client_ip.client_address(request) == FRONT


def test_a_bracketed_ipv6_address_is_read() -> None:
    request = _request(FRONT, {'X-Forwarded-For': '[2001:db8::1]'})
    assert client_ip.client_address(request) == '2001:db8::1'


def test_no_peer_no_address() -> None:
    assert client_ip.client_address(_request(None, {})) is None


def test_the_header_of_no_front_is_never_believed_when_nothing_resolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_ip._RESOLVED, 'addresses', frozenset())
    request = _request(FRONT, {'X-Forwarded-For': '6.6.6.6'})
    assert client_ip.client_address(request) == FRONT


@pytest.mark.asyncio
async def test_the_front_names_are_resolved_once_in_the_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def resolve(names: tuple[str, ...]) -> frozenset[str]:
        calls.append(names)
        return frozenset({'10.0.0.2'})

    monkeypatch.setattr(client_ip, '_resolve', resolve)
    monkeypatch.setattr(client_ip._RESOLVED, 'at', -client_ip.RESOLVE_TTL)
    await client_ip.refresh_trusted_fronts(now=1000.0)
    await client_ip.refresh_trusted_fronts(now=1010.0)
    assert calls == [client_ip.TRUSTED_FRONTS]
    assert client_ip.trusted_front_addresses() == frozenset({'10.0.0.2'})
    await client_ip.refresh_trusted_fronts(now=1031.0)
    assert len(calls) == 2


def test_an_unresolvable_name_trusts_nobody() -> None:
    assert client_ip._resolve(('no-such-service.invalid',)) == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize('layout', ['home', 'scale'])
async def test_the_loopback_peer_is_the_front_on_the_home_layout_only(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """One container runs the front and the Python API there, and the front calls 127.0.0.1: every
    visitor was recorded, and rate limited, as 127.0.0.1."""
    monkeypatch.setenv('OP_LAYOUT', layout)
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *_a, **_k: [(0, 0, 0, '', (FRONT, 0))])
    monkeypatch.setattr(client_ip, '_resolve', RESOLVE)
    monkeypatch.setattr(client_ip._RESOLVED, 'at', -client_ip.RESOLVE_TTL)
    await client_ip.refresh_trusted_fronts(now=1000.0)
    sent = {'X-Forwarded-For': '198.51.100.7', 'X-Forwarded-Proto': 'https'}
    inside, stranger = _request('127.0.0.1', sent), _request(STRANGER, sent)
    home = layout == 'home'
    assert client_ip.client_address(inside) == ('198.51.100.7' if home else '127.0.0.1')
    assert client_ip.request_is_https(inside) is home
    assert client_ip.client_address(_request(FRONT, sent)) == '198.51.100.7'
    assert client_ip.client_address(stranger) == STRANGER
