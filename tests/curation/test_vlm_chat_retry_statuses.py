"""Which refused or failed chat calls are sent again, as the providers document it: a 429 for used-up
credit or a spend limit never is (https://developers.openai.com/api/docs/guides/error-codes; the
``details.error_code`` case is the form of Claude's Messages API,
https://platform.claude.com/docs/en/api/errors), and a 429 or 503 that names a wait is waited for."""

from __future__ import annotations

import asyncio
import email.utils
from typing import Any

import httpx
import pytest

from src.services.labeling import vlm_client
from src.services.labeling.vlm_models import VlmRequestRejectedError


class _Endpoint:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, _request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


async def _post(endpoint: _Endpoint) -> dict[str, Any]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as client:
        return await vlm_client.post_chat_with_retry(
            client,
            'http://vlm.invalid/v1/chat/completions',
            {},
            {},
            vlm_client._TokenBucket(1000.0),
        )


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds tenacity sleeps between tries; none of them is slept."""
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(asyncio, 'sleep', sleep)
    return slept


def _error(status: int, headers: dict[str, str] | None = None, **error: Any) -> httpx.Response:
    return httpx.Response(status, headers=headers, json={'error': {'message': 'stop', **error}})


OK = httpx.Response(200, json={'choices': []})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        {'code': 'credit_balance_exhausted'},
        {'code': 'organization_spend_limit_exceeded'},
        {'code': 'project_spend_limit_exceeded'},
        {'code': 'api_key_spend_limit_exceeded'},
        {'code': 'organization_usage_limit_exceeded'},
        {'code': 'insufficient_quota'},
        {'type': 'insufficient_quota'},
        {'type': 'rate_limit_error', 'details': {'error_code': 'enforced_spend_limit_reached'}},
    ],
    ids=lambda e: str(e.get('code') or e.get('details') or e['type']),
)
async def test_a_429_for_used_up_credit_is_a_refusal_of_the_endpoint(
    waits: list[float], error: dict[str, Any]
) -> None:
    endpoint = _Endpoint(_error(429, **error))

    with pytest.raises(VlmRequestRejectedError, match='HTTP 429: stop') as raised:
        await _post(endpoint)

    assert raised.value.may_be_the_picture is False
    assert (endpoint.calls, waits) == (1, [])


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [429, 503])
async def test_a_named_wait_is_waited(waits: list[float], status: int) -> None:
    endpoint = _Endpoint(_error(status, {'Retry-After': '7'}, code=429), OK)

    assert await _post(endpoint) == {'choices': []}
    assert waits == [7.0]


@pytest.mark.asyncio
async def test_a_wait_named_as_a_date_is_waited(waits: list[float]) -> None:
    past = email.utils.formatdate(0, usegmt=True)
    endpoint = _Endpoint(_error(429, {'Retry-After': past}), OK)

    assert await _post(endpoint) == {'choices': []}
    assert waits == [0.0]


@pytest.mark.asyncio
async def test_a_wait_longer_than_ours_is_left_to_the_caller(waits: list[float]) -> None:
    endpoint = _Endpoint(_error(429, {'Retry-After': '3600'}))

    with pytest.raises(httpx.HTTPStatusError):
        await _post(endpoint)

    assert (endpoint.calls, waits) == (1, [])


@pytest.mark.asyncio
async def test_a_429_without_a_named_wait_backs_off(waits: list[float]) -> None:
    endpoint = _Endpoint(_error(429, type='rate_limit_error'))

    with pytest.raises(httpx.HTTPStatusError):
        await _post(endpoint)

    assert (endpoint.calls, waits) == (3, [1.0, 2.0])
