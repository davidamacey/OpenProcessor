"""``VlmLabeler.ask_json``: a text-only question. The request holds two strings and no picture; a failed
call, a reply that is not one JSON object and an empty reply are ``None``."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.services.labeling.vlm_labeler import VlmLabeler


def _labeler(handler: Any) -> VlmLabeler:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return VlmLabeler(
        base_url='http://vlm.invalid/v1',
        model='m',
        client=client,
        requests_per_second=1000.0,
        usage_source=None,
    )


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={'choices': [{'message': {'content': content}}]})


@pytest.mark.asyncio
async def test_the_request_is_two_strings_and_the_object_comes_back() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _reply('```json\n{"rule": null}\n```')

    assert await _labeler(handler).ask_json('be brief', 'the beach') == {'rule': None}
    messages = seen[0]['messages']
    assert [m['role'] for m in messages] == ['system', 'user']
    assert [m['content'] for m in messages] == ['be brief', 'the beach']
    assert 'image' not in json.dumps(seen[0])


@pytest.mark.asyncio
@pytest.mark.parametrize('content', ['[1, 2]', 'I think so', '', '"text"'])
async def test_a_reply_that_is_not_one_object_is_no_answer(content: str) -> None:
    assert await _labeler(lambda _r: _reply(content)).ask_json('s', 'u') is None


@pytest.mark.asyncio
async def test_a_failed_call_is_no_answer() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={'error': 'down'})

    assert await _labeler(handler).ask_json('s', 'u') is None
