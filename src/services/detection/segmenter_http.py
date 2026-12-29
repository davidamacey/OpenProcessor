"""One-shot segmenter calls for the API process.

The detection worker talks to the segmenter through
``scripts/curation/worker/client.py``, which carries a per-host circuit
breaker, retry budget and metrics; none of that belongs in an author's
"try this prompt" call, and ``src`` must not import from ``scripts``.

Two plain calls, both returning EVERY candidate (the worker keeps the
selection step for itself), optionally with mask polygons, and both reporting
an outage as :class:`SegmenterCallError` so it can never be mistaken for "the
prompt found nothing":

- ``POST /segment``: one prompt on one crop (:func:`segment_once`, the region
  test);
- ``POST /segment/prompts``: every prompt of an open-vocabulary pass on one
  image, the image encoded once (:func:`segment_prompts_once`).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx

from src.config.env import env_str
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.segmenter_state import health_status, post_until_not_busy
from src.utils.upstream_errors import describe_upstream_error


if TYPE_CHECKING:
    from collections.abc import Sequence

#: How many candidates the worker asks the segmenter for per crop (its client
#: default); a test run asks for the same, so it shows what the worker sees.
DEFAULT_MAX_CANDIDATES = 4

#: The most prompts one ``POST /segment/prompts`` takes (the segmenter answers 422 above it);
#: an open-vocabulary set never enables more targets than this (a test pins the two together).
MAX_PROMPTS = 32

#: Wall-clock bound for one test call (the segmenter's own cold start is
#: reported by ``GET /health``, not waited out here).
DEFAULT_TIMEOUT_S = 30.0


class SegmenterCallError(RuntimeError):
    """The segmenter could not answer (unreachable, non-2xx, unreadable reply)."""


@dataclass(frozen=True)
class SegmentCandidateData:
    """One raw segmenter candidate, in the submitted crop's normalized frame."""

    bbox_norm: tuple[float, float, float, float]
    score: float
    mask_iou: float | None
    mask_polygon: list[tuple[float, float]] | None


@dataclass(frozen=True)
class SegmentPrompt:
    """One prompt of a ``POST /segment/prompts`` call: its text, its top-K and its score floor
    (``None``: the segmenter's own default)."""

    text: str
    max_candidates: int
    min_score: float | None = None


@dataclass(frozen=True)
class PromptResult:
    """One prompt's answer, in the slot of the request's prompt. ``error`` is why this prompt alone
    failed (its ``candidates`` are then empty); ``None`` when it was answered."""

    prompt: str
    candidates: list[SegmentCandidateData]
    error: str | None


def first_segmenter_url() -> str | None:
    """The first URL of ``OP_SEGMENTER_URL`` (it may list several), or
    ``None`` when no segmenter is configured."""
    raw = env_str('OP_SEGMENTER_URL')
    first = raw.split(',')[0].strip().rstrip('/')
    return first or None


def _candidate(raw: Any) -> SegmentCandidateData | None:
    if not isinstance(raw, dict):
        return None
    bbox = raw.get('bbox_norm')
    if not isinstance(bbox, list | tuple) or len(bbox) != 4:
        return None
    polygon = raw.get('mask_polygon')
    return SegmentCandidateData(
        bbox_norm=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        score=float(raw.get('score') or 0.0),
        mask_iou=float(raw['mask_iou']) if raw.get('mask_iou') is not None else None,
        mask_polygon=[(float(x), float(y)) for x, y in polygon] if polygon else None,
    )


def _candidates(raw: Any) -> list[SegmentCandidateData]:
    """The readable candidates of a reply's list, in order; a malformed entry is dropped, an
    unreadable list is a :class:`SegmenterCallError`."""
    try:
        parsed = [_candidate(c) for c in raw or []]
    except (TypeError, ValueError) as exc:
        msg = f'segmenter call failed: unreadable candidate: {type(exc).__name__}'
        raise SegmenterCallError(msg) from exc
    return [c for c in parsed if c is not None]


async def _post_json(
    url: str,
    route: str,
    payload: dict[str, Any],
    *,
    timeout_s: float,
    client: httpx.AsyncClient | None,
) -> dict[str, Any]:
    """``POST {url}{route}``; the JSON object of a 2xx reply. A busy answer is waited out
    (:func:`post_until_not_busy`); a redirect is never followed."""
    owned = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s, follow_redirects=False)
    try:
        resp = await post_until_not_busy(
            lambda: http.post(f'{url.rstrip("/")}{route}', json=payload, timeout=timeout_s)
        )
        resp.raise_for_status()
        body = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        msg = f'segmenter call failed: {describe_upstream_error(exc)}'
        raise SegmenterCallError(msg) from exc
    finally:
        if owned:
            await http.aclose()
    if not isinstance(body, dict):
        msg = 'segmenter call failed: the reply is not a JSON object'
        raise SegmenterCallError(msg)
    return body


async def segment_once(
    url: str,
    jpeg: bytes,
    prompt: str,
    *,
    max_candidates: int,
    return_masks: bool,
    min_score: float | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    client: httpx.AsyncClient | None = None,
) -> list[SegmentCandidateData]:
    """``POST {url}/segment`` for one crop; every candidate, score order as served.

    Raises :class:`SegmenterCallError` on any transport failure, non-2xx
    status or unreadable body. A redirect is never followed.
    """
    payload = {
        'crop_jpeg_b64': base64.b64encode(jpeg).decode('ascii'),
        'text_prompt': prompt,
        'max_candidates': max_candidates,
        'return_masks': return_masks,
    }
    if min_score is not None:
        payload['min_score'] = min_score
    body = await _post_json(url, '/segment', payload, timeout_s=timeout_s, client=client)
    return _candidates(body.get('candidates'))


async def segment_prompts_once(
    url: str,
    jpeg: bytes,
    prompts: Sequence[SegmentPrompt],
    *,
    return_masks: bool,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    client: httpx.AsyncClient | None = None,
) -> list[PromptResult]:
    """``POST {url}/segment/prompts``: ``prompts`` (1 to :data:`MAX_PROMPTS`) on one image, which the
    segmenter encodes once. One :class:`PromptResult` per prompt, in the request's order; a prompt
    that failed alone carries its ``error`` and the others are still answered.

    Raises :class:`SegmenterCallError` on a count outside the limit, any transport failure, non-2xx
    status, or a reply that is unreadable or does not answer exactly the prompts sent, in order.
    """
    if not 1 <= len(prompts) <= MAX_PROMPTS:
        msg = f'segmenter call failed: {len(prompts)} prompts (1 to {MAX_PROMPTS} are allowed)'
        raise SegmenterCallError(msg)
    payload = {
        'crop_jpeg_b64': base64.b64encode(jpeg).decode('ascii'),
        'prompts': [_prompt_body(p) for p in prompts],
        'return_masks': return_masks,
    }
    body = await _post_json(url, '/segment/prompts', payload, timeout_s=timeout_s, client=client)
    results = body.get('results')
    if not isinstance(results, list) or len(results) != len(prompts):
        msg = 'segmenter call failed: the reply does not answer each prompt sent'
        raise SegmenterCallError(msg)
    out: list[PromptResult] = []
    for sent, raw in zip(prompts, results, strict=True):
        if not isinstance(raw, dict) or raw.get('prompt') != sent.text:
            msg = 'segmenter call failed: the reply answers other prompts than were sent'
            raise SegmenterCallError(msg)
        error = raw.get('error')
        out.append(
            PromptResult(
                sent.text,
                [] if error else _candidates(raw.get('candidates')),
                None if error is None else str(error),
            )
        )
    return out


def _prompt_body(prompt: SegmentPrompt) -> dict[str, Any]:
    body: dict[str, Any] = {'text_prompt': prompt.text, 'max_candidates': prompt.max_candidates}
    if prompt.min_score is not None:
        body['min_score'] = prompt.min_score
    return body


async def segmenter_instances(url: str, *, timeout_s: float = 3.0) -> int | None:
    """``instances`` from the segmenter's ``GET /health`` (its in-flight
    forward capacity), 1 for a model that is not loaded but takes work, or
    ``None`` when there is no segmenter to count on."""
    try:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=False) as http:
            resp = await http.get(f'{url.rstrip("/")}/health')
            resp.raise_for_status()
            body = resp.json()
            value = body.get('instances')
            usable = health_status(body) != 'unavailable'
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return 1 if usable else None


async def segment_image_prompts_http(
    jpeg: bytes, prompts: Sequence[SegmentPrompt], *, return_masks: bool
) -> list[list[RegionCandidate]]:
    """One whole-image call to the first configured segmenter for every prompt, as
    :class:`RegionCandidate` lists (``bbox_norm`` / ``mask_polygon`` in the submitted image's frame),
    one list per prompt in order. Raises :class:`SegmenterCallError` when no segmenter is configured,
    it cannot answer, or any one prompt failed: a prompt that was not answered is never "no hit"
    (the pass would then delete that prompt's earlier detections)."""
    url = first_segmenter_url()
    if url is None:
        msg = 'segmenter call failed: OP_SEGMENTER_URL is not configured'
        raise SegmenterCallError(msg)
    answered = await segment_prompts_once(url, jpeg, prompts, return_masks=return_masks)
    for result in answered:
        if result.error is not None:
            msg = f'segmenter call failed: prompt {result.prompt!r}: {result.error}'
            raise SegmenterCallError(msg)
    return [
        [
            RegionCandidate(
                bbox_norm=c.bbox_norm,
                score=c.score,
                source='sam3',
                rectangularity=c.mask_iou,
                mask_polygon=tuple(c.mask_polygon) if c.mask_polygon else None,
            )
            for c in result.candidates
        ]
        for result in answered
    ]


__all__ = [
    'DEFAULT_MAX_CANDIDATES',
    'DEFAULT_TIMEOUT_S',
    'MAX_PROMPTS',
    'PromptResult',
    'SegmentCandidateData',
    'SegmentPrompt',
    'SegmenterCallError',
    'first_segmenter_url',
    'segment_image_prompts_http',
    'segment_once',
    'segment_prompts_once',
    'segmenter_instances',
]
