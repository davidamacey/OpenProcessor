"""How a bulk run sends one batch of paths through the ingest route.

The runner talks to a :class:`BatchSender`; in production that is
:class:`HttpBatchSender` aimed at the API's own listening socket, so batches land
on every ``api`` worker process rather than only the one that owns the run.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Protocol

import httpx
from prometheus_client.parser import text_string_to_metric_families
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.config.engine_client import refused_words
from src.core.logging import get_logger
from src.services.curation.bulk_ingest.limits import (
    BATCH_REQUEST_TIMEOUT_S,
    MAX_SENDER_CONNECTIONS,
    metrics_url as default_metrics_url,
)
from src.services.curation.bulk_ingest.object_store import ObjectRef
from src.tasks.runtime.job_keys import authorization_header
from src.utils.http_download import parse_retry_after


if TYPE_CHECKING:
    from collections.abc import Generator, Mapping


_STAGE_METRIC = 'op_pipeline_stage_seconds'
logger = get_logger(__name__)


#: Attempts at one batch the route answers with a retryable 503 (``database_busy``, the frame engine
#: outage) or that could not reach the API at all (it is restarting); the last failure then
#: fails the batch as a whole, recorded as the transient ``busy``. The backoff (1 s doubling to
#: 30 s, or the server's ``Retry-After`` when longer) adds up to about two and a half minutes over
#: these attempts, longer than the API takes to come back after a restart (measured 38 s).
BUSY_MAX_ATTEMPTS = 10
#: Attempts at one batch whose request went out and then broke (the API was killed or restarted
#: under it). The batch is idempotent (a stored photo is found again by its content hash), so one
#: more try is safe; the number stays small because the same break can be a file that crashes the
#: worker, and the last failure then uses an attempt of the files as before.
INTERRUPTED_MAX_ATTEMPTS = 3
RETRY_SLEEP = asyncio.sleep
_BACKOFF = wait_exponential_jitter(initial=1.0, max=30.0)
# The connection was never made, so no worker saw the request (httpx exception hierarchy:
# https://www.python-httpx.org/exceptions/).
_NOT_CONNECTED = (httpx.ConnectError, httpx.ConnectTimeout)
# The connection broke while the request or its answer was on it. A timeout is not here: a file
# that hangs the worker must not be sent again for as long as the request timeout, six times over.
_BROKEN_IN_FLIGHT = (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError)
# What the front answers when the Python API broke under a request it had already forwarded.
_BAD_GATEWAY = 502


class BatchRequestError(Exception):
    """The ingest route refused or failed a batch as a whole."""


class BatchInterruptedError(BatchRequestError):
    """The request went out and the API broke under it (a broken connection, or the front's 502).
    Not :class:`BatchBusyError`: it may be a file that crashes the worker, so after
    :data:`INTERRUPTED_MAX_ATTEMPTS` tries it fails the batch and uses an attempt."""


class BatchBusyError(BatchRequestError):
    """The batch was not processed, so sending it again is safe: the route answered 503 with
    ``Retry-After``, or no connection could be made (``retry_after`` 0: the API is not up).
    Failures after the request went out (a broken connection, the front's 502, a read timeout)
    are not this: they may have been caused by a file that crashes or hangs the worker, so they
    are a plain :class:`BatchRequestError` and use an attempt (a broken connection or a 502 is
    tried again a few times first, see :class:`BatchInterruptedError`)."""

    def __init__(self, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class BatchSignInRefusedError(Exception):
    """The route answered that an engine refuses this server (503 ``engine_credentials_refused``, its sentence
    as the text): nothing was stored, sending again gets the same answer, and the files are not at fault. Not a
    :class:`BatchRequestError`, so no file is recorded as failed for it."""


def _refusal_of(response: httpx.Response) -> str:
    if response.status_code != 503:
        return ''
    try:
        return refused_words(response.json())
    except ValueError:
        return ''


def _wait_for_busy(state: RetryCallState) -> float:
    """The longer of the server's ``Retry-After`` and a jittered exponential backoff (tenacity
    docs: https://tenacity.readthedocs.io/en/stable/#waiting-before-retrying)."""
    outcome = state.outcome
    exc = outcome.exception() if outcome is not None else None
    hinted = exc.retry_after if isinstance(exc, BatchBusyError) else 0.0
    return max(hinted, _BACKOFF(state))


class BatchSender(Protocol):
    """Sends one batch of paths through the ingest route and returns its
    ``BatchIngestResponse`` body."""

    async def post_batch(
        self,
        paths: list[str],
        *,
        source: str,
        run_id: str,
        stages: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        """Send one batch. ``stages`` are the stages these files skip on top of the run's (the batch holds one set)."""
        ...

    async def stage_seconds(self) -> dict[str, float] | None:
        """Cumulative pipeline seconds per stage over all API workers; ``None`` when the
        metrics cannot be read (an outage, not "no stages")."""
        ...


class HttpBatchSender:
    """``POST {base}/projects/{project}/ingest/batch`` over HTTP. In production
    ``base`` is the API's own listening address, so batches land on every worker
    process; the route enforces the project binding, the source roots and the
    per-request size cap exactly as for any other client."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_prefix: str,
        project: str,
        metrics_url: str | None = None,
        stages: Mapping[str, bool] | None = None,
    ) -> None:
        self._client = client
        # The stages the run skips; sent with every batch, left out of the body when none.
        self._stages = dict(stages or {})
        # The front refuses /metrics on its public port; the stage timers live in the Python app.
        self._metrics_url = metrics_url or default_metrics_url()
        self._batch_url = f'{api_prefix}/projects/{project}/ingest/batch'

    def _request_body(
        self,
        paths: list[str],
        source: str,
        run_id: str,
        stages: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        return {
            'items': [{'path': p, 'source': source} for p in paths],
            'ingest_run_id': run_id,
            **self._stages_field(stages),
        }

    def _stages_field(self, batch: Mapping[str, bool] | None) -> dict[str, Any]:
        """The run's skipped stages and the batch's own: both only skip, so their union is the batch's set."""
        skipped = {**(batch or {}), **self._stages}
        return {'stages': skipped} if skipped else {}

    def _answer(self, body: dict[str, Any], paths: list[str]) -> dict[str, Any]:  # noqa: ARG002  # interface method; this implementation does not need the argument
        return body

    async def post_batch(
        self,
        paths: list[str],
        *,
        source: str,
        run_id: str,
        stages: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        interrupted = 0

        def retryable(exc: BaseException) -> bool:
            nonlocal interrupted
            if isinstance(exc, BatchInterruptedError):
                interrupted += 1
                return interrupted < INTERRUPTED_MAX_ATTEMPTS
            return isinstance(exc, BatchBusyError)

        async for attempt in AsyncRetrying(
            retry=retry_if_exception(retryable),
            wait=_wait_for_busy,
            stop=stop_after_attempt(BUSY_MAX_ATTEMPTS),
            sleep=RETRY_SLEEP,
            reraise=True,
        ):
            with attempt:
                return await self._post_once(paths, source, run_id, stages)
        raise AssertionError('unreachable')  # pragma: no cover - AsyncRetrying always yields

    async def _post_once(
        self, paths: list[str], source: str, run_id: str, stages: Mapping[str, bool] | None
    ) -> dict[str, Any]:
        try:
            resp = await self._client.post(
                self._batch_url,
                json=self._request_body(paths, source, run_id, stages),
                timeout=BATCH_REQUEST_TIMEOUT_S,
            )
        except _NOT_CONNECTED as exc:
            raise BatchBusyError(f'{type(exc).__name__}: {exc}'[:300], 0.0) from exc
        except _BROKEN_IN_FLIGHT as exc:
            raise BatchInterruptedError(f'{type(exc).__name__}: {exc}'[:300]) from exc
        except httpx.HTTPError as exc:
            raise BatchRequestError(f'{type(exc).__name__}: {exc}'[:300]) from exc
        if words := _refusal_of(resp):
            raise BatchSignInRefusedError(words)
        if resp.status_code != 200:
            message = f'HTTP {resp.status_code}: {resp.text[:250]}'
            retry_after = (
                parse_retry_after(resp.headers.get('Retry-After'), http_date=False)
                if resp.status_code == 503
                else None
            )
            if retry_after is not None:
                raise BatchBusyError(message, retry_after)
            if resp.status_code == _BAD_GATEWAY:
                raise BatchInterruptedError(message)
            raise BatchRequestError(message)
        body: dict[str, Any] = resp.json()
        return self._answer(body, paths)

    async def stage_seconds(self) -> dict[str, float] | None:
        try:
            resp = await self._client.get(self._metrics_url, timeout=30.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning(
                'stage_timings_unavailable', url=self._metrics_url, error=type(exc).__name__
            )
            return None
        totals: dict[str, float] = {}
        for family in text_string_to_metric_families(resp.text):
            for sample in family.samples:
                if sample.name == f'{_STAGE_METRIC}_sum':
                    totals[sample.labels['stage']] = sample.value
        return totals

    async def aclose(self) -> None:
        await self._client.aclose()


class ObjectBatchSender(HttpBatchSender):
    """The same sender for ``s3://`` references: ``POST .../ingest/objects``. The
    route may store an object under the etag it actually fetched, so each result is
    matched back to the reference the run sent by bucket and key."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_prefix: str,
        project: str,
        metrics_url: str | None = None,
        stages: Mapping[str, bool] | None = None,
    ) -> None:
        super().__init__(
            client, api_prefix=api_prefix, project=project, metrics_url=metrics_url, stages=stages
        )
        self._batch_url = f'{api_prefix}/projects/{project}/ingest/objects'

    def _request_body(
        self,
        paths: list[str],
        source: str,
        run_id: str,
        stages: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        items = []
        for uri in paths:
            ref = ObjectRef.parse(uri)
            item: dict[str, Any] = {'bucket': ref.bucket, 'key': ref.key, 'etag': ref.etag}
            if ref.version_id:
                item['version_id'] = ref.version_id
            items.append(item)
        return {
            'items': items,
            'source': source,
            'ingest_run_id': run_id,
            **self._stages_field(stages),
        }

    def _answer(self, body: dict[str, Any], paths: list[str]) -> dict[str, Any]:
        sent: dict[tuple[str, str], list[ObjectRef]] = {}
        for uri in paths:
            ref = ObjectRef.parse(uri)
            sent.setdefault((ref.bucket, ref.key), []).append(ref)
        answered: set[str] = set()
        extra: list[dict[str, Any]] = []
        for result in body.get('results', []):
            identifier = result.get('source_identifier') or result.get('image_path') or ''
            try:
                got = ObjectRef.parse(identifier)
            except ValueError:
                continue
            rows = sent.get((got.bucket, got.key), [])
            same = [r for r in rows if r.version_id == got.version_id]
            match = next((r for r in same if r.etag == got.etag), None) or (
                same[0] if same else None
            )
            if match is None:
                continue
            result['image_path'] = match.to_uri()
            answered.add(match.to_uri())
            # Another row of the same object (a stale etag of a replaced key) was
            # fetched as this same current object, so it settles the same way.
            extra.extend(
                {**result, 'image_path': r.to_uri()}
                for r in same
                if r is not match and r.to_uri() not in answered
            )
            answered.update(r.to_uri() for r in same)
        body['results'] = [*body.get('results', []), *extra]
        return body


class JobKeyAuth(httpx.Auth):
    """Every request of the run carries its job's current API key, and a request made outside a job that
    holds one is refused before it is sent (httpx custom authentication schemes,
    https://www.python-httpx.org/advanced/authentication/#custom-authentication-schemes)."""

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers.update(authorization_header())
        yield request


def make_client(base_url: str) -> httpx.AsyncClient:
    """A client of the run's job: every request carries the job's API key (``bulk_ingest_run`` has
    ``api_scopes``), and a client made outside a job refuses to send."""
    return httpx.AsyncClient(
        base_url=base_url,
        limits=httpx.Limits(max_connections=MAX_SENDER_CONNECTIONS),
        auth=JobKeyAuth(),
    )


def url_sender(
    base_url: str,
    *,
    api_prefix: str,
    project: str,
    objects: bool = False,
    stages: Mapping[str, bool] | None = None,
) -> HttpBatchSender:
    """A sender aimed at an explicit API address (a job has no request to take the
    listening socket from). ``stages`` are the stages the run skips, sent with every batch."""
    cls = ObjectBatchSender if objects else HttpBatchSender
    return cls(make_client(base_url), api_prefix=api_prefix, project=project, stages=stages)
