"""The API-side segmenter call used by ``POST /region_profiles/test``.

It is a plain one-shot HTTP call (no worker circuit breaker) that returns
EVERY candidate with its polygon, so an author sees what a prompt finds."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest

from src.services.detection.open_vocab_set import MAX_ENABLED_TARGETS_CEILING
from src.services.detection.segmenter_http import (
    MAX_PROMPTS,
    SegmenterCallError,
    SegmentPrompt,
    first_segmenter_url,
    segment_image_prompts_http,
    segment_once,
    segment_prompts_once,
)


def _client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_every_candidate_is_returned_with_its_polygon_and_the_request_is_exact() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == 'http://seg:8000/segment'
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                'candidates': [
                    {
                        'bbox_norm': [0.1, 0.1, 0.4, 0.4],
                        'score': 0.9,
                        'mask_iou': 0.8,
                        'mask_polygon': [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                    },
                    {'bbox_norm': [0.5, 0.5, 0.9, 0.9], 'score': 0.4, 'mask_iou': None},
                    {'bbox_norm': [0.5], 'score': 0.3},
                ],
                'elapsed_ms': 3.0,
                'crop_size': [10, 10],
                'prompt': 'wheel',
            },
        )

    async with _client(handler) as http:
        out = await segment_once(
            'http://seg:8000/',
            b'JPEG',
            'wheel',
            max_candidates=8,
            return_masks=True,
            client=http,
        )

    assert seen == [
        {
            'crop_jpeg_b64': base64.b64encode(b'JPEG').decode(),
            'text_prompt': 'wheel',
            'max_candidates': 8,
            'return_masks': True,
        }
    ]
    # The malformed third entry is dropped; the other two keep order.
    assert [c.score for c in out] == [0.9, 0.4]
    assert out[0].bbox_norm == (0.1, 0.1, 0.4, 0.4)
    assert out[0].mask_iou == 0.8
    assert out[0].mask_polygon == [(0.1, 0.1), (0.4, 0.1), (0.4, 0.4)]
    assert out[1].mask_polygon is None


@pytest.mark.asyncio
async def test_a_transport_failure_or_bad_reply_is_a_typed_error_not_an_empty_list() -> None:
    """An outage must not look like "the prompt found nothing"."""

    def down(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError('refused')

    def five_hundred(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text='loading')

    def not_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='<html>')

    for handler in (down, five_hundred, not_json):
        async with _client(handler) as http:
            with pytest.raises(SegmenterCallError):
                await segment_once(
                    'http://seg:8000',
                    b'x',
                    'wheel',
                    max_candidates=4,
                    return_masks=False,
                    client=http,
                )


@pytest.mark.asyncio
async def test_a_redirect_is_not_followed() -> None:
    hits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(str(request.url))
        return httpx.Response(302, headers={'location': 'http://evil.example/segment'})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(SegmenterCallError):
            await segment_once(
                'http://seg:8000', b'x', 'wheel', max_candidates=4, return_masks=False, client=http
            )
    assert hits == ['http://seg:8000/segment']


def test_the_first_configured_url_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_SEGMENTER_URL', ' http://a:8000/ , http://b:8000')
    assert first_segmenter_url() == 'http://a:8000'
    monkeypatch.setenv('OP_SEGMENTER_URL', '')
    assert first_segmenter_url() is None
    monkeypatch.delenv('OP_SEGMENTER_URL')
    assert first_segmenter_url() is None


def _prompts_reply(*results: dict[str, Any]) -> dict[str, Any]:
    return {'results': list(results), 'crop_size': [10, 10], 'elapsed_ms': 3.0}


_WHEEL = {
    'prompt': 'wheel',
    'candidates': [
        {
            'bbox_norm': [0.1, 0.1, 0.4, 0.4],
            'score': 0.9,
            'mask_iou': 0.8,
            'mask_polygon': [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
        }
    ],
    'error': None,
}


@pytest.mark.asyncio
async def test_one_prompts_call_carries_every_prompt_and_each_answer_stays_in_its_slot() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(
            200,
            json=_prompts_reply(
                _WHEEL, {'prompt': 'door', 'candidates': [], 'error': 'bad prompt'}
            ),
        )

    async with _client(handler) as http:
        out = await segment_prompts_once(
            'http://seg:8000/',
            b'JPEG',
            [SegmentPrompt('wheel', 4, 0.4), SegmentPrompt('door', 20)],
            return_masks=True,
            client=http,
        )

    assert seen == [
        (
            'http://seg:8000/segment/prompts',
            {
                'crop_jpeg_b64': base64.b64encode(b'JPEG').decode(),
                'prompts': [
                    {'text_prompt': 'wheel', 'max_candidates': 4, 'min_score': 0.4},
                    {'text_prompt': 'door', 'max_candidates': 20},
                ],
                'return_masks': True,
            },
        )
    ]
    assert [(r.prompt, r.error) for r in out] == [('wheel', None), ('door', 'bad prompt')]
    assert out[0].candidates[0].mask_polygon == [(0.1, 0.1), (0.4, 0.1), (0.4, 0.4)]
    assert out[1].candidates == []


@pytest.mark.asyncio
async def test_a_prompts_reply_that_does_not_match_the_request_is_a_typed_error() -> None:
    """A short, reordered or unreadable answer must never be read as "no hit" for a prompt."""
    replies = [
        httpx.Response(200, json=_prompts_reply()),
        httpx.Response(200, json=_prompts_reply({**_WHEEL, 'prompt': 'door'})),
        httpx.Response(200, json={'results': 'no'}),
        httpx.Response(200, json=_prompts_reply({'prompt': 'wheel', 'candidates': 3})),
        httpx.Response(422, json={'detail': 'too many prompts'}),
        httpx.Response(200, text='<html>'),
    ]
    for reply in replies:
        async with _client(lambda _r, reply=reply: reply) as http:
            with pytest.raises(SegmenterCallError):
                await segment_prompts_once(
                    'http://seg:8000',
                    b'x',
                    [SegmentPrompt('wheel', 4)],
                    return_masks=False,
                    client=http,
                )


@pytest.mark.asyncio
async def test_more_prompts_than_the_segmenter_takes_are_refused_before_any_call() -> None:
    def never(_request: httpx.Request) -> httpx.Response:
        raise AssertionError('no request may be sent')

    async with _client(never) as http:
        for prompts in ([], [SegmentPrompt(f'p{i}', 1) for i in range(MAX_PROMPTS + 1)]):
            with pytest.raises(SegmenterCallError):
                await segment_prompts_once(
                    'http://seg:8000', b'x', prompts, return_masks=False, client=http
                )


def test_a_set_never_enables_more_targets_than_one_call_takes() -> None:
    assert MAX_ENABLED_TARGETS_CEILING <= MAX_PROMPTS


@pytest.mark.asyncio
async def test_a_failed_prompt_fails_the_whole_image_call_so_an_outage_is_never_no_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://seg:8000')

    async def answer(*_a: Any, **_k: Any) -> Any:
        from src.services.detection.segmenter_http import PromptResult

        return [PromptResult('wheel', [], None), PromptResult('door', [], 'model failed')]

    monkeypatch.setattr('src.services.detection.segmenter_http.segment_prompts_once', answer)
    with pytest.raises(SegmenterCallError, match=r"'door'.*model failed"):
        await segment_image_prompts_http(
            b'x', [SegmentPrompt('wheel', 4), SegmentPrompt('door', 4)], return_masks=False
        )


@pytest.mark.asyncio
async def test_the_image_call_maps_each_prompts_candidates_and_needs_a_configured_segmenter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_SEGMENTER_URL', raising=False)
    with pytest.raises(SegmenterCallError, match='not configured'):
        await segment_image_prompts_http(b'x', [SegmentPrompt('wheel', 4)], return_masks=False)

    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://seg:8000')

    async def answer(url: str, jpeg: bytes, prompts: Any, **_k: Any) -> Any:
        from src.services.detection.segmenter_http import PromptResult, SegmentCandidateData

        hit = SegmentCandidateData((0.1, 0.1, 0.4, 0.4), 0.9, 0.8, [(0.1, 0.1), (0.4, 0.4)])
        return [PromptResult('wheel', [hit], None), PromptResult('door', [], None)]

    monkeypatch.setattr('src.services.detection.segmenter_http.segment_prompts_once', answer)
    out = await segment_image_prompts_http(
        b'x', [SegmentPrompt('wheel', 4), SegmentPrompt('door', 4)], return_masks=True
    )
    assert [len(found) for found in out] == [1, 0]
    assert out[0][0].source == 'sam3'
    assert out[0][0].bbox_norm == (0.1, 0.1, 0.4, 0.4)
    assert out[0][0].rectangularity == 0.8
    assert out[0][0].mask_polygon == ((0.1, 0.1), (0.4, 0.4))
