"""The region worker's combined call: a picture the provider refuses alone has no verdict (the
no-verdict cap ends it) and costs the others nothing; a refusal of the endpoint releases the items
and holds the project back before they are fetched again."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from curation.test_stage_b_combined_orchestration import Harness, _resolution, _task
from curation.vlm_refusing_endpoint import RefusingEndpoint, jpeg
from scripts.curation.worker import flow, stage_a, stage_b
from scripts.curation.worker.vlm_outage import VlmOutage
from src.services.labeling import vlm_client
from src.services.labeling.vlm_models import (
    CombinedCrop,
    CombinedTransportError,
    RegionCrop,
    VlmRequestRejectedError,
)


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vlm_client, 'RETRY_WAIT_MIN_S', 0.0)
    monkeypatch.setattr(vlm_client, 'RETRY_WAIT_MAX_S', 0.0)


def _crops(*names: str) -> list[CombinedCrop]:
    return [CombinedCrop(crop_id=n, jpeg_bytes=jpeg(n)) for n in names]


@pytest.mark.asyncio
async def test_one_refused_picture_has_no_verdict_and_the_others_keep_theirs() -> None:
    endpoint = RefusingEndpoint(bad={'b'})

    replies = await endpoint.labeler().label_combined_batch(
        _crops('a', 'b', 'c'), class_names=['widget']
    )

    assert replies['b'] is None
    assert replies['a'] is not None
    assert replies['c'] is not None
    assert endpoint.calls == [['a', 'b', 'c'], ['a'], ['b'], ['c'], ['neutral']]


@pytest.mark.asyncio
async def test_a_lone_refused_picture_has_no_verdict_while_the_endpoint_answers() -> None:
    endpoint = RefusingEndpoint(bad={'a'})

    replies = await endpoint.labeler().label_combined_batch(_crops('a'))

    assert replies == {'a': None}
    assert endpoint.calls == [['a'], ['neutral']]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('endpoint', 'names'),
    [
        (RefusingEndpoint(no_pictures=True), ('a', 'b')),
        (RefusingEndpoint(status=400), ('a',)),
        (RefusingEndpoint(status=401), ('a', 'b')),
    ],
    ids=['every-picture', 'lone-and-probe', 'bad-key'],
)
async def test_a_refusal_that_is_not_one_pictures_is_a_transport_error(
    endpoint: RefusingEndpoint, names: tuple[str, ...]
) -> None:
    with pytest.raises(CombinedTransportError, match='HTTP 40'):
        await endpoint.labeler().label_combined_batch(_crops(*names))


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 401, 403])
async def test_replies_given_before_the_endpoint_refused_are_kept(status: int) -> None:
    """Credit or a limit used up after the first call: that reply stays, the others are left out
    (not sent), never marked as pictures without a verdict."""
    endpoint = RefusingEndpoint(runs_out=(1, status))

    replies = await endpoint.labeler().label_combined_batch(
        _crops('a', 'b', 'c'), class_names=['widget'], images_per_call=1
    )

    assert list(replies) == endpoint.calls[0]
    assert len(endpoint.calls) == 3 + (status != 401)  # 400 and 403 are probed once
    assert replies[endpoint.calls[0][0]] is not None


@pytest.mark.asyncio
async def test_two_refused_pictures_have_no_verdict() -> None:
    endpoint = RefusingEndpoint(bad={'a', 'b'})

    replies = await endpoint.labeler().label_combined_batch(_crops('a', 'b'))

    assert replies == {'a': None, 'b': None}
    assert len(endpoint.calls) == 4  # together, alone, alone, one probe


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'failure', [503, 429, httpx.ReadTimeout], ids=['503', 'exhausted-429', 'timeout']
)
async def test_one_failing_call_keeps_the_replies_of_the_others(failure: Any) -> None:
    endpoint = RefusingEndpoint(failing={'b': failure})

    replies = await endpoint.labeler().label_combined_batch(
        _crops('a', 'b', 'c'), class_names=['widget'], images_per_call=1
    )

    assert sorted(replies) == ['a', 'c']
    assert len(endpoint.calls) == 2 + 3  # the failing call is tried three times


@pytest.mark.asyncio
async def test_the_stage_writes_the_answered_and_releases_the_failed_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = RefusingEndpoint(failing={'b': httpx.ReadTimeout})
    h = _harness(monkeypatch, endpoint)
    monkeypatch.setattr(h.rt.vlm, 'max_images_per_call', 1)

    written = await h.run([_named('a'), _named('b'), _named('c')])

    assert [t.crop_id for t in written] == ['a', 'c']
    assert 'b' not in h.ctx.in_flight
    assert not h.ctx.vlm_outage.waiting('alpha')
    assert dict(h.ctx.metrics).get('combined_parse_failure') is None
    assert len(endpoint.calls) == 2 + 3


@pytest.mark.asyncio
async def test_two_refused_pictures_end_at_the_cap_over_the_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = RefusingEndpoint(bad={'a', 'b'})
    h = _harness(monkeypatch, endpoint)

    for _round in range(2):
        assert await h.run([_named('a'), _named('b')]) == []
    last = await h.run([_named('a'), _named('b')])

    assert [t.crop_id for t in last] == ['a', 'b']
    assert not h.ctx.vlm_outage.waiting('alpha')
    assert h.ctx.metrics['combined_no_verdict_cap_hits'] == 2
    assert len(endpoint.calls) == 3 * 4  # a round: together, alone, alone, probe


@pytest.mark.asyncio
async def test_a_split_call_that_times_out_costs_only_its_own_crop() -> None:
    endpoint = RefusingEndpoint(bad={'b'}, failing={'c': httpx.ReadTimeout})

    replies = await endpoint.labeler().label_combined_batch(
        _crops('a', 'b', 'c'), class_names=['widget']
    )

    assert sorted(replies) == ['a', 'b']
    assert replies['a'] is not None
    assert replies['b'] is None
    assert len(endpoint.calls) == 1 + 2 + 3 + 1  # together, a, b, c three times, the probe


# ---- the worker's real stage and producer ------------------------------------


def _harness(monkeypatch: pytest.MonkeyPatch, endpoint: RefusingEndpoint) -> Harness:
    h = Harness(monkeypatch)
    h.rt.vlm = endpoint.labeler()

    async def resolve(_candidates: Any, reply: Any, **kw: Any) -> Any:
        h.resolve_calls.append({'reply': reply, **kw})
        if reply is None and not kw.get('force_resolve'):
            return _resolution('no_verdict', status=None, boxes=[])
        return _resolution()

    monkeypatch.setattr(stage_b, 'resolve_combined_reply', resolve)
    return h


def _named(name: str) -> Any:
    task = _task(name)
    task.crop_jpeg = jpeg(name)
    return task


@pytest.mark.asyncio
async def test_the_stage_writes_the_others_and_the_cap_ends_the_refused_picture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = RefusingEndpoint(bad={'b'})
    h = _harness(monkeypatch, endpoint)

    first = await h.run([_named('a'), _named('b'), _named('c')])
    assert [t.crop_id for t in first] == ['a', 'c']
    assert 'b' not in h.ctx.in_flight
    assert not h.ctx.vlm_outage.waiting('alpha')

    assert await h.run([_named('b')]) == []
    last = await h.run([_named('b')])

    assert [t.crop_id for t in last] == ['b']
    assert h.resolve_calls[-1]['force_resolve'] is True
    assert h.ctx.metrics['combined_no_verdict_cap_hits'] == 1
    assert len([c for c in endpoint.calls if 'b' in c]) == 4  # in the call of three, then 3 alone
    assert len(endpoint.calls) == 9  # a round: with b alone, then b alone; a probe each


@pytest.mark.asyncio
async def test_the_stage_releases_what_the_endpoint_refused_and_writes_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = RefusingEndpoint(runs_out=(1, 402))
    h = _harness(monkeypatch, endpoint)
    monkeypatch.setattr(h.rt.vlm, 'max_images_per_call', 1)

    written = await h.run([_named('a'), _named('b'), _named('c')])

    assert len(endpoint.calls) == 3
    assert [t.crop_id for t in written] == endpoint.calls[0]
    assert h.ctx.in_flight.isdisjoint({'a', 'b', 'c'} - {t.crop_id for t in written})
    assert len(h.resolve_calls) == 1  # the other two counted no attempt
    assert dict(h.ctx.metrics).get('combined_parse_failure') is None


class _Clock:
    """Simulated time: every sleep advances it, so backoffs pass without waiting."""

    def __init__(self) -> None:
        self.now = 0.0


async def _poll_rounds(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: RefusingEndpoint,
    *,
    seconds: float,
    recovers_at: float | None = None,
) -> tuple[Harness, list[float]]:
    """The real producer, stage A (with its visibility question) and stage B for ``seconds`` of
    simulated time, over items with no region detector; the segmenter and the writer are stood in
    for. Returns the times at which the endpoint was called. At ``recovers_at`` the endpoint takes
    large calls again."""
    h = _harness(monkeypatch, endpoint)
    h.rt.profile = SimpleNamespace(detector_model=None)
    h.rt.item_text_enabled = False
    h.rt.vlm_available = True
    clock = _Clock()
    h.ctx.vlm_outage = VlmOutage(first_s=5.0, clock=lambda: clock.now)
    called_at: list[float] = []
    real_call = RefusingEndpoint.__call__

    def timed(self: RefusingEndpoint, request: Any) -> Any:
        called_at.append(clock.now)
        if len(called_at) > 500:  # a hot loop: end it and let the assertions say so
            h.ctx.stop_event.set()
        return real_call(self, request)

    monkeypatch.setattr(RefusingEndpoint, '__call__', timed)
    real_sleep = asyncio.sleep
    producer_task = asyncio.current_task()

    async def sleep(duration: float) -> None:
        clock.now += duration
        if recovers_at is not None and clock.now >= recovers_at:
            endpoint.refuses_above = None
        await real_sleep(0)
        # The producer's next poll comes after the stages finished or gave back all they hold, however slow the host.
        waited_until = time.monotonic() + 20
        while duration and asyncio.current_task() is producer_task and h.ctx.in_flight:
            assert time.monotonic() < waited_until, f'the stages still hold {h.ctx.in_flight}'
            await real_sleep(0.001)
        if clock.now >= seconds:
            h.ctx.stop_event.set()

    class _Claims:
        def __init__(self, _stream: str) -> None:
            pass

        async def select(self, projects: list[Any], *, busy: Any) -> list[Any]:
            return projects

        async def arelease_all(self) -> None:
            return None

    async def nothing(*_a: Any, **_kw: Any) -> None:
        return None

    async def fetch(*, registry: Any, exclude_ids: list[str], **_kw: Any) -> list[Any]:
        if not registry.active_projects():
            return []
        return [_named(n) for n in ('a', 'b') if n not in exclude_ids]

    async def segmenter() -> None:
        while True:
            await h.ctx.combined_q.put(await h.ctx.sam_q.get())

    async def writer() -> None:
        while True:
            done = await h.ctx.out_q.get()
            h.ctx.in_flight.discard(done.crop_id)

    async def not_secondary(_task: Any) -> bool:
        return False

    monkeypatch.setattr(stage_a, 'bind_task_project', lambda _t: None)
    monkeypatch.setattr(stage_a, '_is_secondary_shape', not_secondary)
    monkeypatch.setattr(stage_a, 'VLM_CHUNK_DRAIN_TIMEOUT', 0.001)
    project = SimpleNamespace(slug='alpha')
    h.ctx.args = SimpleNamespace(
        batch_size=8, poll_interval=5.0, claim_poll_interval=5.0, continuous=True
    )
    h.ctx.project_registry = MagicMock()
    h.ctx.project_registry.ensure_fresh = nothing
    h.ctx.project_registry.active_projects = lambda: [project]
    monkeypatch.setattr(flow, 'ProjectClaims', _Claims)
    monkeypatch.setattr(flow, '_wait_while_gpu_claimed', nothing)
    monkeypatch.setattr(flow, 'wait_while_models_load', nothing)
    monkeypatch.setattr(flow, 'fetch_pending_multi_project', fetch)
    monkeypatch.setattr(flow, 'write_liveness', lambda *_a, **_kw: None)
    monkeypatch.setattr(flow, 'is_project_paused', lambda _p: False)
    monkeypatch.setattr(flow.asyncio, 'sleep', sleep)
    monkeypatch.setattr(stage_b, 'VLM_CHUNK_DRAIN_TIMEOUT', 0.001)

    stages = [
        asyncio.create_task(stage)
        for stage in (
            stage_a.stage_a_consumer(h.ctx, 0),
            stage_a.stage_a_vlm_visible(h.ctx, 0),
            segmenter(),
            stage_b.stage_b_combined(h.ctx, 0),
            writer(),
        )
    ]
    try:
        await asyncio.wait_for(flow.producer(h.ctx, nothing), 90)
    finally:
        for task in stages:
            task.cancel()
        await asyncio.gather(*stages, return_exceptions=True)
    return h, called_at


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'calls_per_round'),
    [(401, 1), (400, 4)],  # 400 may be a picture: the two go alone once, then the probe
)
async def test_a_bad_key_is_called_once_per_growing_pause_not_in_a_loop(
    monkeypatch: pytest.MonkeyPatch, status: int, calls_per_round: int
) -> None:
    h, called_at = await _poll_rounds(monkeypatch, RefusingEndpoint(status=status), seconds=200.0)

    # one poll (5 s) until the pause is over, one more until the items reach stage B: the pauses
    # of 5, 10, 20, 40 and 60 s are all in the gaps
    rounds = [5.0, 15.0, 30.0, 55.0, 100.0, 165.0]
    # the visibility question once, before anything had failed
    assert called_at == [5.0] + [t for t in rounds for _ in range(calls_per_round)]
    reason = h.ctx.vlm_outage.reason()
    assert reason is not None
    assert 'alpha' in reason
    assert 'env@None' in reason
    assert f'HTTP {status}' in reason
    assert 'the provider says no' in reason
    assert h.resolve_calls == []  # nothing written, nothing counted toward the no-verdict cap
    assert dict(h.ctx.metrics).get('combined_no_verdict_cap_hits') is None


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [402, 429])
async def test_a_refused_combined_call_does_not_keep_paying_for_the_visibility_question(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """Little credit (a 402 reckoned from ``max_tokens``) or a rate limit can hold the small
    visibility call and refuse the large combined one, for hours."""
    endpoint = RefusingEndpoint(refuses_above=(1024, status))

    h, _called_at = await _poll_rounds(monkeypatch, endpoint, seconds=3600.0)

    asked = [p['max_tokens'] for p in endpoint.payloads]
    assert asked.count(1024) == 1
    # one combined call per pause (5, 15, 30, 55, 100, 165 s, then every 65 s), three tries of
    # it for a 429
    assert len(asked) == 1 + 58 * (3 if status == 429 else 1)
    assert h.resolve_calls == []


@pytest.mark.asyncio
async def test_the_visibility_question_is_asked_again_after_a_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = RefusingEndpoint(refuses_above=(1024, 402))

    h, _called_at = await _poll_rounds(monkeypatch, endpoint, seconds=200.0, recovers_at=100.0)

    asked = [p['max_tokens'] for p in endpoint.payloads]
    refused = 1 + 4  # the question, then the combined call at 5, 15, 30 and 55 s
    assert asked[:refused] == [1024, 6144, 6144, 6144, 6144]
    # the first call after the recovery is still without the question; its answer brings it back
    assert asked[refused : refused + 2] == [6144, 1024]
    assert h.resolve_calls
    assert not h.ctx.vlm_outage.waiting('alpha')


@pytest.mark.asyncio
async def test_an_answer_ends_the_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint = RefusingEndpoint(status=401)
    h = _harness(monkeypatch, endpoint)
    await h.run([_named('a'), _named('b')])
    assert h.ctx.vlm_outage.waiting('alpha')

    held = await h.run([_named('a')])

    assert held == []
    assert len(endpoint.calls) == 1  # while the project is held back nothing is sent
    assert 'a' not in h.ctx.in_flight
    endpoint.status = None
    h.ctx.vlm_outage.failed('beta', 'x')
    h.ctx.vlm_outage.recovered('alpha')
    assert [t.crop_id for t in await h.run([_named('a')])] == ['a']
    assert h.ctx.vlm_outage.reason() == 'project beta: x'


@pytest.mark.asyncio
async def test_a_refused_visibility_call_keeps_the_verdicts_of_the_calls_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = RefusingEndpoint(bad={'c'}, visible=False)
    h = _harness(monkeypatch, endpoint)
    h.rt.vlm = endpoint.labeler(max_images_per_call=2)
    monkeypatch.setattr(stage_a, 'bind_task_project', lambda _t: None)
    for name in ('a', 'b', 'c', 'd'):
        await h.ctx.vlm_visible_q.put(_named(name))
    await h.ctx.vlm_visible_q.put(None)

    await asyncio.wait_for(stage_a.stage_a_vlm_visible(h.ctx, 0), 30)

    written = [h.ctx.out_q.get_nowait() for _ in range(h.ctx.out_q.qsize())]
    unsure = [h.ctx.sam_q.get_nowait() for _ in range(h.ctx.sam_q.qsize())]
    assert [t.crop_id for t in written if t is not None] == ['a', 'b']
    assert [t.crop_id for t in unsure if t is not None] == ['c', 'd']
    assert len(endpoint.calls) == 2


@pytest.mark.asyncio
async def test_a_visibility_question_refused_whole_is_still_raised() -> None:
    """The endpoint test reports the provider's refusal from it."""
    endpoint = RefusingEndpoint(status=400)
    crops = [RegionCrop(crop_id=c, jpeg_bytes=jpeg(c)) for c in ('a', 'b', 'c', 'd')]

    with pytest.raises(VlmRequestRejectedError, match='HTTP 400'):
        await endpoint.labeler(max_images_per_call=2).region_visible_batch(crops)

    assert len(endpoint.calls) == 2
