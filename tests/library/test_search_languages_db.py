"""Search in another language against the database (pending wave run): the parser reads a Spanish sentence,
and the translator is asked for exactly the words the parser left, never a name or place it resolved."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from _exclusion_worlds import _listed, create_person_rule
from _memories_world import bound

from src.db.session import async_session_factory
from src.schemas.curation.library_understand import UnderstandQuery
from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.library import search_language as sl, settings, understand


SENTENCE = 'Ana en la playa el verano pasado'


class Endpoint:
    """A recording model endpoint at ``url``: its labeler and every request body it was sent."""

    def __init__(self, url: str) -> None:
        self.seen: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.seen.append(json.loads(request.content))
            reply = json.dumps({'english': 'beach'})
            return httpx.Response(200, json={'choices': [{'message': {'content': reply}}]})

        self.labeler = VlmLabeler(
            base_url=url,
            model='m',
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            requests_per_second=1000.0,
            usage_source=None,
        )


def _use(monkeypatch: pytest.MonkeyPatch, endpoint: Endpoint) -> None:
    async def active() -> VlmLabeler:
        return endpoint.labeler

    monkeypatch.setattr(settings, 'active_labeler', active)
    monkeypatch.setattr(sl, '_cache', sl.new_cache())


async def _text(world: dict[str, Any], words: str) -> sl.SearchText:
    async with bound(world), async_session_factory()() as session:
        return await sl.search_text(session, world['project'], words)


async def _understood(world: dict[str, Any], words: str) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await understand.understand_in(
            session, world['project'], UnderstandQuery(q=words), 'es'
        )


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_spanish_sentence_reads_into_a_person_a_season_and_the_word(
    world: dict[str, Any],
) -> None:
    _listed(world)
    answer = await _understood(world, SENTENCE)
    assert [c.kind for c in answer.chips] == ['person', 'date']
    assert answer.words == 'playa'


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_request_is_the_words_the_parser_left_and_no_resolved_name(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _listed(world)
    endpoint = Endpoint('http://localhost:8000/v1')
    _use(monkeypatch, endpoint)
    left = (await _understood(world, SENTENCE)).words
    out = await _text(world, SENTENCE)
    assert out.meaning_text == 'beach'
    sent = [m['content'] for r in endpoint.seen for m in r['messages'] if m['role'] == 'user']
    assert sent == [left]
    assert 'Ana' not in json.dumps(endpoint.seen)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_under_a_hide_rule_is_a_word_and_the_request_equals_what_the_parser_serves(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _listed(world)
    await create_person_rule(world, 'hide')
    endpoint = Endpoint('http://localhost:8000/v1')
    _use(monkeypatch, endpoint)
    left = (await _understood(world, SENTENCE)).words
    await _text(world, SENTENCE)
    sent = [m['content'] for r in endpoint.seen for m in r['messages'] if m['role'] == 'user']
    assert sent == [left]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize('url', ['http://192.168.1.20:8000/v1', 'http://100.64.0.5:8000/v1'])
async def test_a_model_on_the_lan_or_a_tailnet_gets_nothing_with_local(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    _listed(world)
    endpoint = Endpoint(url)
    _use(monkeypatch, endpoint)
    out = await _text(world, SENTENCE)
    assert endpoint.seen == []
    assert out.meaning_text == SENTENCE
