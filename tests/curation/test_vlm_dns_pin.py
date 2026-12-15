"""DNS-rebinding window (#101): the VLM connection goes to the address that
passed the URL policy, never to whatever the name resolves to afterwards.

The connect target is observed one layer above the socket: httpcore's
``connect_tcp`` is replaced by a recorder that refuses the connection, so
what is asserted is the host the real client actually asked the network
layer to open."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpcore
import httpx
import pytest

import src.services.labeling.vlm_url_policy as policy
from src.services.labeling import vlm_factory
from src.services.labeling.vlm_endpoint_body import VlmEndpointBody
from src.services.labeling.vlm_endpoint_probe import probe_endpoint
from src.services.labeling.vlm_endpoints import VlmEndpoint
from src.services.labeling.vlm_factory import VlmEndpointDeniedError, labeler_for
from src.services.labeling.vlm_pinning import AddressPin, PinnedTransport
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


GOOD = '10.0.0.9'
EVIL = '10.0.0.66'  # also private/allowed by policy: only the pin can tell the two apart
METADATA = '169.254.169.254'
SLEEP_BUDGET_S = 10.0  # the most sleep one selection-path test asks for with DNS failing (3 s today); a retry loop backs off for longer


class _Dns:
    def __init__(self) -> None:
        self.answer: dict[str, list[str]] = {}
        self.calls: list[str] = []

    def __call__(self, host: str) -> list[str]:
        self.calls.append(host)
        return list(self.answer.get(host, []))


@pytest.fixture(autouse=True)
def _no_network() -> None:
    """Override the suite-wide stub: these tests install their own connect
    recorders or talk to a real loopback listener."""


@pytest.fixture
def dns(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> _Dns:
    table = _Dns()
    monkeypatch.setattr(policy, '_resolve', table)
    monkeypatch.setenv('OP_VLM_SECRETS_DIR', str(tmp_path))
    policy.reset_policy_caches()
    vlm_factory.reset_labeler_cache()
    return table


@pytest.fixture
def connects(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Every (host, port) the HTTP stack asks the network layer to open."""
    seen: list[tuple[str, int]] = []

    async def connect_tcp(self: Any, host: str, port: int, **_kw: Any) -> Any:
        seen.append((host, port))
        raise httpcore.ConnectError('recorded, not connected')

    monkeypatch.setattr(
        'httpcore._backends.anyio.AnyIOBackend.connect_tcp', connect_tcp, raising=True
    )
    return seen


def _endpoint(base_url: str, **body: Any) -> VlmEndpoint:
    return VlmEndpoint(
        name='one',
        source='stored',
        revision=1,
        body=VlmEndpointBody(base_url=base_url, model='m', **body),
        etag='e',
        last_probe=None,
    )


@pytest.mark.asyncio
async def test_a_rebound_name_still_connects_to_the_validated_address(
    dns: _Dns, connects: list[tuple[str, int]]
) -> None:
    dns.answer['vlm.corp.example'] = [GOOD]
    labeler = labeler_for(
        _endpoint('http://vlm.corp.example:8000/v1'), GENERIC_ITEM_PACK, usage_source=None
    )

    dns.answer['vlm.corp.example'] = [EVIL]  # the name is rebound after validation
    with pytest.raises(httpx.ConnectError):
        await labeler._post_chat({'x': 1}, attempts=1)

    assert connects == [(GOOD, 8000)]
    await labeler.aclose()


@pytest.mark.asyncio
async def test_the_pinned_client_does_not_resolve_the_name_itself(
    dns: _Dns, connects: list[tuple[str, int]]
) -> None:
    dns.answer['vlm.corp.example'] = [GOOD]
    labeler = labeler_for(
        _endpoint('http://vlm.corp.example/v1'), GENERIC_ITEM_PACK, usage_source=None
    )
    resolved_by_policy = len(dns.calls)
    with pytest.raises(httpx.ConnectError):
        await labeler._post_chat({}, attempts=1)
    assert len(dns.calls) == resolved_by_policy
    assert [h for h, _ in connects] == [GOOD]
    await labeler.aclose()


@pytest.mark.asyncio
async def test_a_recheck_that_now_resolves_somewhere_denied_refuses_and_never_connects(
    dns: _Dns, connects: list[tuple[str, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    clock = {'t': 1000.0}
    monkeypatch.setattr(vlm_factory, 'time', SimpleNamespace(monotonic=lambda: clock['t']))
    dns.answer['vlm.corp.example'] = [GOOD]
    labeler = labeler_for(
        _endpoint('http://vlm.corp.example/v1'), GENERIC_ITEM_PACK, usage_source=None
    )

    dns.answer['vlm.corp.example'] = [METADATA]
    clock['t'] += vlm_factory._RECHECK_S + 1
    with pytest.raises(VlmEndpointDeniedError):
        await labeler._post_chat({}, attempts=1)
    assert connects == []
    await labeler.aclose()


@pytest.mark.asyncio
async def test_a_recheck_that_passes_re_pins_to_its_fresh_answer(
    dns: _Dns, connects: list[tuple[str, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    clock = {'t': 1000.0}
    monkeypatch.setattr(vlm_factory, 'time', SimpleNamespace(monotonic=lambda: clock['t']))
    dns.answer['vlm.corp.example'] = [GOOD]
    labeler = labeler_for(
        _endpoint('http://vlm.corp.example/v1'), GENERIC_ITEM_PACK, usage_source=None
    )

    dns.answer['vlm.corp.example'] = [EVIL]  # a legitimately moved container
    clock['t'] += vlm_factory._RECHECK_S + 1
    with pytest.raises(httpx.ConnectError):
        await labeler._post_chat({}, attempts=1)
    assert connects == [(EVIL, 80)]
    await labeler.aclose()


@pytest.mark.asyncio
async def test_a_literal_ip_endpoint_is_not_pinned(
    dns: _Dns, connects: list[tuple[str, int]]
) -> None:
    labeler = labeler_for(
        _endpoint('http://10.0.0.5:8000/v1'), GENERIC_ITEM_PACK, usage_source=None
    )
    with pytest.raises(httpx.ConnectError):
        await labeler._post_chat({}, attempts=1)
    assert connects == [('10.0.0.5', 8000)]
    await labeler.aclose()


@pytest.mark.asyncio
async def test_the_probe_connects_only_to_its_vetted_address(
    dns: _Dns, connects: list[tuple[str, int]]
) -> None:
    dns.answer['vlm.corp.example'] = [GOOD]
    real_vet = vlm_factory.vet_endpoint_body

    def rebinding_vet(body: VlmEndpointBody, *, is_env: bool) -> Any:
        vetted = real_vet(body, is_env=is_env)
        dns.answer['vlm.corp.example'] = [EVIL]  # rebound right after the check
        return vetted

    from unittest import mock

    with mock.patch.object(vlm_factory, 'vet_endpoint_body', rebinding_vet):
        record = await probe_endpoint(
            VlmEndpointBody(base_url='http://vlm.corp.example/v1', model='m'), api_key='k'
        )
    assert not record.ok
    assert {h for h, _ in connects} == {GOOD}


@pytest.mark.asyncio
async def test_the_probe_refuses_a_host_that_now_resolves_to_a_denied_address(
    dns: _Dns, connects: list[tuple[str, int]]
) -> None:
    dns.answer['vlm.corp.example'] = [METADATA]
    record = await probe_endpoint(
        VlmEndpointBody(base_url='http://vlm.corp.example/v1', model='m'), api_key='k'
    )
    assert record.ok is False
    assert connects == []
    assert any('Refused' in i['message'] for i in record.issues)


class _Server:
    """A real TCP listener on 127.0.0.1 that records each request's Host
    header and answers per ``mode``."""

    def __init__(self, mode: str = 'ok') -> None:
        self.mode = mode
        self.hosts: list[str] = []
        self.port = 0
        self._server: asyncio.AbstractServer | None = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b'\r\n\r\n')
        lines = head.decode().split('\r\n')
        headers = {k.lower(): v for k, _, v in (ln.partition(': ') for ln in lines[1:] if ln)}
        self.hosts.append(headers.get('host', ''))
        await reader.readexactly(int(headers.get('content-length', '0')))
        if self.mode == 'ok':
            body = b'{"choices": [{"message": {"content": "OK"}}]}'
            writer.write(
                b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'
                + f'Content-Length: {len(body)}\r\n\r\n'.encode()
                + body
            )
            await writer.drain()
        elif self.mode == 'hang':
            await asyncio.sleep(1)
        elif self.mode == 'garbage':
            writer.write(b'not http at all\r\n\r\n')
            await writer.drain()
        writer.close()

    async def __aenter__(self) -> _Server:
        self._server = await asyncio.start_server(self._handle, '127.0.0.1', 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()


@pytest.mark.asyncio
async def test_the_real_labeler_client_reaches_the_pinned_address_with_the_endpoint_host(
    dns: _Dns,
) -> None:
    """Guard against the pin being bypassed: 'vlm.corp.example' does not
    resolve in the OS, so the request can only arrive if the transport dialled
    the vetted 127.0.0.1 -- even though the name was rebound afterwards."""
    async with _Server() as server:
        dns.answer['vlm.corp.example'] = ['127.0.0.1']
        labeler = labeler_for(
            _endpoint(f'http://vlm.corp.example:{server.port}/v1'),
            GENERIC_ITEM_PACK,
            usage_source=None,
        )
        dns.answer['vlm.corp.example'] = [EVIL]
        reply = await labeler._post_chat({'x': 1}, attempts=1)
        await labeler.aclose()
    assert reply['choices'][0]['message']['content'] == 'OK'
    assert server.hosts == [f'vlm.corp.example:{server.port}']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('mode', 'expected'),
    [('hang', httpx.ReadTimeout), ('garbage', httpx.RemoteProtocolError)],
)
async def test_transport_errors_surface_as_the_httpx_types_the_retry_code_matches(
    mode: str, expected: type[Exception]
) -> None:
    from src.services.labeling.vlm_client import _RETRYABLE_HTTPX_EXCEPTIONS

    async with _Server(mode) as server:
        pin = AddressPin('vlm.corp.example', ['127.0.0.1'])
        async with httpx.AsyncClient(transport=PinnedTransport(pin), timeout=0.3) as client:
            with pytest.raises(expected) as caught:
                await client.post(f'http://vlm.corp.example:{server.port}/x', json={})
    assert isinstance(caught.value, _RETRYABLE_HTTPX_EXCEPTIONS)


@pytest.mark.asyncio
async def test_a_refused_connection_is_an_httpx_connect_error_and_aclose_is_idempotent() -> None:
    pin = AddressPin('vlm.corp.example', ['127.0.0.1'])
    transport = PinnedTransport(pin)
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get('http://vlm.corp.example:1/')  # nothing listens on port 1
    await transport.aclose()


@pytest.mark.asyncio
async def test_a_connect_failure_falls_to_the_next_vetted_address_only(
    connects: list[tuple[str, int]],
) -> None:
    pin = AddressPin('h.example', [GOOD, '10.0.0.7'])
    async with httpx.AsyncClient(transport=PinnedTransport(pin)) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get('http://h.example/')
    assert [h for h, _ in connects] == [GOOD, '10.0.0.7']


@pytest.mark.asyncio
async def test_a_foreign_host_or_an_empty_pin_is_refused_before_any_connect(
    connects: list[tuple[str, int]],
) -> None:
    async with httpx.AsyncClient(
        transport=PinnedTransport(AddressPin('h.example', [GOOD]))
    ) as client:
        with pytest.raises(httpx.ConnectError, match='not the pinned'):
            await client.get('http://other.example/')
    async with httpx.AsyncClient(transport=PinnedTransport(AddressPin('h.example', []))) as client:
        with pytest.raises(httpx.ConnectError, match='no vetted address'):
            await client.get('http://h.example/')
    assert connects == []


@pytest.mark.asyncio
async def test_https_handshake_uses_the_original_name_for_sni(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the real httpcore stack: the TCP connect goes to the pinned IP
    and the TLS server_hostname (SNI + certificate check) is the name."""
    tls: list[str | None] = []

    class Stream(httpcore.AsyncNetworkStream):
        async def start_tls(
            self,
            ssl_context: Any,
            server_hostname: str | None = None,
            timeout: float | None = None,
        ) -> Any:
            tls.append(server_hostname)
            raise httpcore.ConnectError('stop: the handshake target is known')

        async def aclose(self) -> None:
            return None

    seen: list[str] = []

    async def connect_tcp(self: Any, host: str, port: int, **_kw: Any) -> Stream:
        seen.append(host)
        return Stream()

    monkeypatch.setattr('httpcore._backends.anyio.AnyIOBackend.connect_tcp', connect_tcp)
    async with httpx.AsyncClient(
        transport=PinnedTransport(AddressPin('vlm.corp.example', [GOOD]))
    ) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get('https://vlm.corp.example/v1/models')
    assert seen == [GOOD]
    assert tls == ['vlm.corp.example']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        ValueError('second argument (exceptions) must be a non-empty sequence'),
        OSError('unreachable'),
    ],
)
async def test_an_unmapped_connect_failure_is_a_connect_error(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """anyio raises a bare ValueError (an empty ExceptionGroup) when every
    attempt was cancelled; it must become the retryable ConnectError."""

    async def boom(self: Any, host: str, port: int, **_kw: Any) -> Any:
        raise error

    monkeypatch.setattr('httpcore._backends.anyio.AnyIOBackend.connect_tcp', boom)
    pin = AddressPin('vlm.corp.example', [GOOD])
    async with httpx.AsyncClient(transport=PinnedTransport(pin)) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get('http://vlm.corp.example/')


# A pytest process of its own, once for both modes: the whole tests/ configuration loads in it (about 20 s of
# CPU, 200 s at 16 workers on a loaded host), over the unit-test default.
@pytest.mark.timeout(400)
def test_the_selection_routes_answer_promptly_with_dns_failing() -> None:
    """The whole selection-path file, run with ``socket.getaddrinfo`` failing
    and again with it returning nothing (both modes in the one nested run, by
    the plugin), must finish fast: a refusal is a status, never a retry loop
    against an address that cannot be reached."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    env = {**os.environ, 'PYTHONPATH': str(here)}
    done = subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            '-p',
            'nodns_plugin',
            '-q',
            '--no-cov',
            # A test's first setup imports the whole app (20 s of CPU, 40 s on a host at load 150); the
            # bound is for a hang, the promptness the test proves is the sleep it measures below.
            '--timeout',
            '120',
            '-p',
            'no:cacheprovider',
            str(here / 'test_vlm_selection_paths.py'),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
        cwd=here.parent.parent,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
    # The sleep a test asked for, not its wall time: a retry loop against an unreachable address backs
    # off by sleeping, and the requested time does not stretch on a loaded host.
    asked = {
        found.group(1): float(found.group(2))
        for found in re.finditer(r'^MAX_SLEEP_S (\w+) ([\d.]+)$', done.stdout, re.MULTILINE)
    }
    assert sorted(asked) == ['empty', 'gaierror'], done.stdout[-3000:]
    for mode, seconds in asked.items():
        assert seconds < SLEEP_BUDGET_S, f'{mode}: {seconds}'
    assert 'passed' in done.stdout, done.stdout[-3000:]
