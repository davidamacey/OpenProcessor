"""``VlmLabeler.translate_to_english``: a few typed words and a fixed system line to the endpoint; the reply
is one JSON object with an ``english`` string or no translation."""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.labeling.vlm_labeler_translate import (
    ENGLISH_MAX_CHARS,
    TRANSLATE_MAX_TOKENS,
    TRANSLATE_TIMEOUT_S,
)


if TYPE_CHECKING:
    from src.services.labeling.vlm_endpoint_body import Provider


def _labeler(handler: Any, provider: Provider = 'vllm') -> VlmLabeler:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return VlmLabeler(
        base_url='http://vlm.invalid/v1',
        model='m',
        client=client,
        requests_per_second=1000.0,
        usage_source=None,
        provider=provider,
    )


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={'choices': [{'message': {'content': content}}]})


@pytest.mark.asyncio
async def test_the_request_is_the_system_line_and_the_words_only() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _reply('{"english": "beach"}')

    assert await _labeler(handler).translate_to_english('playa', 'Spanish') == 'beach'
    body = seen[0]
    assert body['messages'] == [
        {
            'role': 'system',
            'content': "Translate the user's Spanish text to English. Reply with the English "
            'translation only. Reply with a JSON object {"english": "..."}.',
        },
        {'role': 'user', 'content': 'playa'},
    ]
    assert body['response_format'] == {'type': 'json_object'}
    assert body['max_tokens'] == TRANSLATE_MAX_TOKENS == 128
    assert body['chat_template_kwargs'] == {'enable_thinking': False}


@pytest.mark.asyncio
async def test_chat_template_kwargs_go_to_vllm_only() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _reply('{"english": "beach"}')

    await _labeler(handler, 'openai_compatible').translate_to_english('playa', 'Spanish')
    assert 'chat_template_kwargs' not in seen[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'content',
    [
        '{"english": "  the  beach "}',
        '```json\n{"english": "  the  beach "}\n```',
    ],
)
async def test_the_english_is_trimmed_and_a_fence_is_read(content: str) -> None:
    assert await _labeler(lambda _r: _reply(content)).translate_to_english('la playa', 'x') == (
        'the beach'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'content',
    [
        'The user wants me to translate the Spanish word playa to English. It means beach.',
        '{"english": ""}',
        '{"english": 3}',
        '[]',
        '{"english": "' + 'a' * (ENGLISH_MAX_CHARS + 1) + '"}',
        '',
    ],
)
async def test_a_reply_that_is_not_one_english_string_is_no_translation(content: str) -> None:
    assert await _labeler(lambda _r: _reply(content)).translate_to_english('playa', 'x') is None


@pytest.mark.asyncio
async def test_a_server_error_is_no_translation_after_exactly_one_request() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, json={'error': 'down'})

    assert await _labeler(handler).translate_to_english('playa', 'x') is None
    assert calls == 1


@pytest.mark.asyncio
async def test_a_call_that_waits_past_the_bound_ends_within_it() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(TRANSLATE_TIMEOUT_S + 30)
        return _reply('{"english": "late"}')

    started = time.monotonic()
    assert await _labeler(handler).translate_to_english('playa', 'x') is None
    # midway to the answer it must not wait for
    assert time.monotonic() - started < TRANSLATE_TIMEOUT_S + 15


@pytest.mark.asyncio
async def test_no_log_line_holds_the_words_or_the_reply(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level('DEBUG')
    secret_words, secret_reply = 'tia ramona', 'aunt ramona'

    def handler(_request: httpx.Request) -> httpx.Response:
        return _reply(f'{{"english": "{secret_reply}"}} trailing text')

    def failing(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={'error': secret_reply})

    assert await _labeler(handler).translate_to_english(secret_words, 'Spanish') is None
    assert await _labeler(failing).translate_to_english(secret_words, 'Spanish') is None
    shown = capsys.readouterr()
    logged = caplog.text + shown.out + shown.err
    assert 'translate_failed' in logged
    assert secret_words not in logged
    assert secret_reply not in logged
