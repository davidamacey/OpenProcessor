"""``VlmLabeler.look_up``: one picture and one fixed question to the endpoint; the reply is one JSON object or
no answer. ``answer_of`` turns the reply into the at-most-400-character text the person reads."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest

from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.labeling.vlm_labeler_lookup import (
    CUT_MARK,
    LOOKUP_QUESTION,
    LOOKUP_SYSTEM,
    answer_of,
)


JPEG = b'\xff\xd8\xff\xe0 a picture \xff\xd9'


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
async def test_the_request_is_one_picture_and_the_fixed_question() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _reply('{"name": "Red fox", "scientific_name": "Vulpes vulpes", "sure": true}')

    reply = await _labeler(handler).look_up(JPEG, LOOKUP_SYSTEM, LOOKUP_QUESTION)

    assert reply == {'name': 'Red fox', 'scientific_name': 'Vulpes vulpes', 'sure': True}
    body = seen[0]
    assert body['response_format'] == {'type': 'json_object'}
    assert body['max_tokens'] == 256
    assert body['messages'][0] == {'role': 'system', 'content': LOOKUP_SYSTEM}
    parts = body['messages'][1]['content']
    assert [p['type'] for p in parts] == ['text', 'image_url']
    assert parts[0]['text'] == LOOKUP_QUESTION
    assert parts[1]['image_url']['url'] == 'data:image/jpeg;base64,' + base64.b64encode(
        JPEG
    ).decode('ascii')


@pytest.mark.asyncio
@pytest.mark.parametrize('content', ['[1, 2]', 'a fox', '', '"text"', '{"name": '])
async def test_a_reply_that_is_not_one_object_is_no_answer(content: str) -> None:
    assert await _labeler(lambda _r: _reply(content)).look_up(JPEG, 's', 'u') is None


@pytest.mark.asyncio
async def test_a_request_the_endpoint_refuses_is_no_answer() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={'error': {'message': 'no images here'}})

    assert await _labeler(handler).look_up(JPEG, 's', 'u') is None


@pytest.mark.parametrize(
    ('reply', 'text'),
    [
        (
            {'name': 'Red fox', 'scientific_name': 'Vulpes vulpes', 'sure': True},
            'Red fox (Vulpes vulpes)',
        ),
        ({'name': 'Eiffel Tower', 'scientific_name': '', 'sure': True}, 'Eiffel Tower'),
        ({'name': 'Eiffel Tower', 'scientific_name': None, 'sure': True}, 'Eiffel Tower'),
        ({'name': 'Oak', 'scientific_name': 'Quercus', 'sure': False}, 'not sure'),
        ({'name': 'not sure', 'scientific_name': '', 'sure': True}, 'not sure'),
        ({'name': '  ', 'sure': True}, 'not sure'),
        ({'sure': True}, 'not sure'),
        ({'name': 12, 'sure': True}, 'not sure'),
    ],
)
def test_the_answer_is_a_name_with_its_scientific_name_or_not_sure(
    reply: dict[str, Any], text: str
) -> None:
    assert answer_of(reply, 400) == text


def test_an_answer_over_the_limit_is_cut_at_a_word_and_marked() -> None:
    name = ' '.join(['wonderful'] * 80)
    out = answer_of({'name': name, 'sure': True}, 400)
    assert len(out) <= 400
    assert out.endswith(CUT_MARK)
    assert not out.removesuffix(CUT_MARK).endswith(' ')
    assert out.removesuffix(CUT_MARK).split(' ')[-1] == 'wonderful'


def test_one_word_over_the_limit_is_cut_hard_and_marked() -> None:
    out = answer_of({'name': 'x' * 900, 'sure': True}, 400)
    assert len(out) == 400
    assert out.endswith(CUT_MARK)


def test_an_answer_at_the_limit_is_kept_whole() -> None:
    name = 'y' * 400
    assert answer_of({'name': name, 'sure': True}, 400) == name
