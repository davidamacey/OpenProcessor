"""The backup command line calls an API that has people now: the administrator's key goes with each call
(chapter 13 INTERFACE section 6; the backup routes are class ``admin``), to the API's address and no other."""

from __future__ import annotations

import argparse
import functools

import httpx
import pytest

from scripts.backup import cli, gateway
from scripts.lib.api_auth import ENV_KEY, ApiKeyError


KEY = 'op_abcd1234_the-secret-part'  # gitleaks:allow
OTHER_KEY = 'op_other000_from-the-environment'  # gitleaks:allow


def _seen_requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={'targets': []})

    monkeypatch.setattr(
        gateway.httpx,
        'Client',
        functools.partial(httpx.Client, transport=httpx.MockTransport(answer)),
    )
    return seen


def test_each_call_carries_the_key_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_KEY, KEY)
    seen = _seen_requests(monkeypatch)
    gateway.ApiGateway().targets()
    assert [r.headers['authorization'] for r in seen] == [f'Bearer {KEY}']


def test_the_flag_wins_over_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_KEY, OTHER_KEY)
    seen = _seen_requests(monkeypatch)
    gateway.ApiGateway(args=argparse.Namespace(api_key=KEY)).targets()
    assert seen[0].headers['authorization'] == f'Bearer {KEY}'


def test_the_key_goes_to_the_api_address_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_KEY, KEY)
    seen = _seen_requests(monkeypatch)
    gate = gateway.ApiGateway()
    gate._client.get('http://elsewhere.example/x')
    assert 'authorization' not in seen[0].headers


def test_no_key_stops_the_command_before_any_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_KEY, raising=False)
    seen = _seen_requests(monkeypatch)
    with pytest.raises(ApiKeyError, match='OP_API_KEY'):
        gateway.ApiGateway()
    assert seen == []


def test_the_commands_that_use_the_api_take_the_key_flag() -> None:
    parsed = cli.build_parser().parse_args(['now', '--api-key', KEY])
    assert parsed.api_key == KEY
    assert cli.build_parser().parse_args(['restore', 'latest', '--api-key', KEY]).api_key == KEY


def test_a_refusal_with_a_message_prints_the_message_not_the_status_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_KEY, KEY)
    body = {'detail': {'error': 'job_busy', 'message': 'another backup job is already active'}}
    monkeypatch.setattr(
        gateway.httpx,
        'Client',
        functools.partial(
            httpx.Client, transport=httpx.MockTransport(lambda _r: httpx.Response(409, json=body))
        ),
    )
    with pytest.raises(gateway.GatewayError, match='another backup job is already active'):
        gateway.ApiGateway().targets()
