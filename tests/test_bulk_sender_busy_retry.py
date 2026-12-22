"""A 503 with Retry-After from the ingest route (``database_busy``, the frame engine down) and a connection
that cannot be made (the API restarts) are a bounded retry of the batch, never a whole-batch
failure; a connection that breaks after the request went out, or a 502, is tried again a few
times; other statuses and a read timeout fail at once."""

from __future__ import annotations

import httpx
import pytest
from structlog.testing import capture_logs

from src.services.curation.bulk_ingest import sender as sender_mod
from src.services.curation.bulk_ingest.sender import BatchRequestError, HttpBatchSender


pytestmark = pytest.mark.asyncio

BUSY = {'error': 'database_busy', 'detail': 'pool timeout'}


slept: list[float] = []


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    slept.clear()

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(sender_mod, 'RETRY_SLEEP', fake_sleep)


def _sender(handler: httpx.MockTransport) -> HttpBatchSender:
    client = httpx.AsyncClient(transport=handler, base_url='http://api')
    return HttpBatchSender(client, api_prefix='/curation', project='p')


async def test_busy_503_is_retried_honouring_retry_after() -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(503, json=BUSY, headers={'Retry-After': '7'})
        return httpx.Response(200, json={'results': []})

    body = await _sender(httpx.MockTransport(handler)).post_batch(
        ['/a.jpg'], source='s', run_id='r'
    )
    assert body == {'results': []}
    assert calls == 3
    assert len(slept) == 2
    assert all(s >= 7 for s in slept)


async def test_busy_503_gives_up_after_bounded_attempts() -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json=BUSY, headers={'Retry-After': '1'})

    with pytest.raises(BatchRequestError, match='HTTP 503'):
        await _sender(httpx.MockTransport(handler)).post_batch(['/a.jpg'], source='s', run_id='r')
    assert calls == sender_mod.BUSY_MAX_ATTEMPTS


async def test_other_status_is_not_retried() -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, text='boom')

    with pytest.raises(BatchRequestError, match='HTTP 500'):
        await _sender(httpx.MockTransport(handler)).post_batch(['/a.jpg'], source='s', run_id='r')
    assert calls == 1


async def test_a_connection_that_cannot_be_made_is_retried_like_a_busy_503() -> None:
    """The API is restarting: nothing was processed, so the batch is sent again."""
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.ConnectError('connection refused')
        return httpx.Response(200, json={'results': []})

    body = await _sender(httpx.MockTransport(handler)).post_batch(
        ['/a.jpg'], source='s', run_id='r'
    )
    assert body == {'results': []}
    assert calls == 3
    assert len(slept) == 2


@pytest.mark.parametrize('error', [httpx.ConnectError('refused'), httpx.ConnectTimeout('slow')])
async def test_a_connection_that_never_comes_up_gives_up_as_busy_with_no_retry_after(
    error: httpx.TransportError,
) -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise error

    with pytest.raises(sender_mod.BatchBusyError) as caught:
        await _sender(httpx.MockTransport(handler)).post_batch(['/a.jpg'], source='s', run_id='r')
    assert calls == sender_mod.BUSY_MAX_ATTEMPTS
    assert caught.value.retry_after == 0.0


async def test_a_failure_after_the_request_went_out_is_not_retried_and_not_busy() -> None:
    """A read timeout: a file that hangs the worker must not be sent again for as long as the
    request timeout, so it fails at once and uses an attempt."""
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout('hung')

    with pytest.raises(BatchRequestError) as caught:
        await _sender(httpx.MockTransport(handler)).post_batch(['/a.jpg'], source='s', run_id='r')
    assert not isinstance(caught.value, sender_mod.BatchBusyError)
    assert calls == 1


def _broken(_req: httpx.Request) -> httpx.Response:
    raise httpx.RemoteProtocolError('server disconnected')


def _bad_gateway(_req: httpx.Request) -> httpx.Response:
    return httpx.Response(502, json={'detail': 'The API did not answer correctly'})


@pytest.mark.parametrize('failing', [_broken, _bad_gateway])
async def test_a_batch_the_api_broke_under_is_tried_again_a_few_times_then_uses_an_attempt(
    failing,
) -> None:
    """The API was killed or restarted under the request (the connection breaks, or the front
    answers 502): the batch is idempotent, so it is sent again, but only a few times because the
    same break can be a file that crashes the worker; then it is no busy outcome (that would
    use no attempt)."""
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return failing(req)

    with pytest.raises(sender_mod.BatchInterruptedError) as caught:
        await _sender(httpx.MockTransport(handler)).post_batch(['/a.jpg'], source='s', run_id='r')
    assert not isinstance(caught.value, sender_mod.BatchBusyError)
    assert calls == sender_mod.INTERRUPTED_MAX_ATTEMPTS


async def test_an_api_restart_under_a_batch_is_survived() -> None:
    """The gate's case: the request is cut (502), the API is then down (503 with Retry-After),
    then it is back: one batch, no failure."""
    answers = [
        httpx.Response(502, json={'detail': 'The API did not answer correctly'}),
        httpx.Response(503, json=BUSY, headers={'Retry-After': '5'}),
        httpx.Response(503, json=BUSY, headers={'Retry-After': '5'}),
        httpx.Response(200, json={'results': []}),
    ]

    def handler(_req: httpx.Request) -> httpx.Response:
        return answers.pop(0)

    body = await _sender(httpx.MockTransport(handler)).post_batch(
        ['/a.jpg'], source='s', run_id='r'
    )
    assert body == {'results': []}
    assert not answers


STAGE_TEXT = (
    '# TYPE op_pipeline_stage_seconds histogram\nop_pipeline_stage_seconds_sum{stage="embed"} 4.5\n'
)


async def test_stage_seconds_reads_the_python_app_metrics_url_not_the_front() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
        if req.url.host == 'api-py':
            return httpx.Response(200, text=STAGE_TEXT)
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url='http://api:8000')
    sender = HttpBatchSender(
        client, api_prefix='/curation', project='p', metrics_url='http://api-py:4613/metrics'
    )
    assert await sender.stage_seconds() == {'embed': 4.5}
    assert seen == ['http://api-py:4613/metrics']


async def test_stage_seconds_failure_is_unavailable_and_logged() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url='http://api:8000')
    sender = HttpBatchSender(
        client, api_prefix='/curation', project='p', metrics_url='http://api-py:4613/metrics'
    )
    with capture_logs() as logs:
        assert await sender.stage_seconds() is None
    assert [e['event'] for e in logs] == ['stage_timings_unavailable']
    assert logs[0]['url'] == 'http://api-py:4613/metrics'
