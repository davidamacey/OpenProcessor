"""The API's client of the frame engine (``engine/crates/frame_engine/``, protocol version 1).

One unary KServe v2 ``ModelInfer`` per image to the model ``frame_engine``
(:mod:`src.domain.frame_engine_wire`), sent through an :class:`AsyncModelPool` opened on the
engine's address (``OP_FRAME_ENGINE_URL``): the same channels, back-pressure and router as every
model call. The engine answers an overload (its device-memory budget or its shared-memory region
stayed full for its bounded wait, or too many requests in flight) with gRPC
``RESOURCE_EXHAUSTED``. A photo is a unit of work that waits its turn: the overload is retried
with a jittered exponential backoff until the caller's budget is spent (``process(deadline_s=)``:
``DEADLINE_SECONDS`` for a worker, ``SYNC_DEADLINE_SECONDS`` for a person waiting on a request;
tenacity ``stop_before_delay`` and ``wait_exponential_jitter``,
https://tenacity.readthedocs.io/en/stable/#stopping), an UNAVAILABLE engine or a call lost in transit ``RETRIES`` times.
tenacity checks a stop only between tries, so each try also gets a gRPC deadline of at most the
time left (tritonclient ``client_timeout``: the longest the request may take end to end).
The pool's own retry is off (``retries=0``): its 10 ms steps do not outlast a busy card. What is
left is an :class:`EngineCallError`, whose ``overloaded`` says whether the last answer was the
overload status and whose ``budget_spent`` says the caller's budget ended the retries.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import grpc
import numpy as np
from prometheus_client import Counter
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    stop_before_delay,
    wait_exponential,
    wait_exponential_jitter,
)

from src.config.frame_engine import CONNECT_TIMEOUT_MS, frame_engine_url
from src.core.logging import get_logger
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.content_ref import PhotoFile
from src.domain.storage_keys import rust_key
from src.utils.retry import MODEL_CALL_ERRORS, note_refused_sign_in


if TYPE_CHECKING:
    from src.clients.model_pool import AsyncModelPool


logger = get_logger(__name__)

OP_ENGINE_CALL_FAILURES_TOTAL = Counter(
    'op_engine_call_failures_total',
    "Failed attempts of the API's frame-engine calls, by gRPC code (UNAVAILABLE, INTERNAL, "
    'RESOURCE_EXHAUSTED, ...; NOT_GRPC for a socket or timeout error) and outcome: retried (the '
    'call was sent again) or exhausted (it was not, and the photo failed).',
    labelnames=('code', 'outcome'),
)

#: Retries of an UNAVAILABLE engine or a call lost in transit after the first try (a restarting
#: engine is the caller's to wait out: the bulk run's 503 backoff); an overload is not counted,
#: the deadline ends it.
RETRIES = 3
#: One photo's whole pipeline (decode, detector, encoder, crop JPEGs) plus the engine's waits: the
#: timeout of one try.
TIMEOUT_SECONDS = 120.0
#: How long a worker's or the bulk run's photo waits for the engine across overload retries.
DEADLINE_SECONDS = 120.0
#: How long a request that a person waits on (one photo, an inline engine call) waits for the
#: engine in all. The callers of such a request give up at 60 s (the gate client's timeout, the
#: usual proxy limit) and the request has stages besides the engine (fingerprint, capture, the
#: database commit), so the engine gets half of it: about five of the engine's 4 s slab waits, and
#: 30 times a photo's normal 0.25 to 0.9 s.
SYNC_DEADLINE_SECONDS = 30.0
#: The shortest gRPC deadline of a try: a budget that is nearly spent still sends a real deadline.
MIN_TRY_SECONDS = 0.05
RETRY_SLEEP = asyncio.sleep
MIB = 1024 * 1024
#: The API's channels to the engine, defined here and nowhere else (the engine's own server side is
#: ``engine/crates/frame_engine/src/front/mod.rs`` holds the engine's side; the two must agree. gRPC keepalive guide and the C-core keepalive document
#: (https://github.com/grpc/grpc/blob/master/doc/keepalive.md): a client that pings while no call
#: is in flight needs ``keepalive_permit_without_calls`` on the server too, and its
#: ``keepalive_time_ms`` may not be below the server's
#: ``http2.min_ping_interval_without_data_ms`` (the document's "Received a GOAWAY with
#: ENHANCE_YOUR_CALM" answers); a client that gets that GOAWAY doubles its keepalive time
#: (gRFC A8). ``http2.max_pings_without_data`` is 0 (no limit): at its default of 2 an idle
#: channel stops pinging after two pings, so a dead engine is not noticed until the next call.
ENGINE_KEEPALIVE_TIME_MS = 30000
ENGINE_KEEPALIVE_TIMEOUT_MS = 10000
ENGINE_CHANNEL_OPTIONS: tuple[tuple[str, int], ...] = (
    ('grpc.keepalive_time_ms', ENGINE_KEEPALIVE_TIME_MS),
    ('grpc.keepalive_timeout_ms', ENGINE_KEEPALIVE_TIMEOUT_MS),
    ('grpc.keepalive_permit_without_calls', 1),
    ('grpc.http2.max_pings_without_data', 0),
    # a photo and its crop JPEGs, far under this
    ('grpc.max_send_message_length', 512 * MIB),
    ('grpc.max_receive_message_length', 512 * MIB),
    # a restarted engine is reached within about the reconnect cap (gRPC connection backoff:
    # the default delay grows towards 120 s) and its recreated address is found again at once
    ('grpc.initial_reconnect_backoff_ms', 250),
    # the time one connection attempt gets, not a delay: see CONNECT_TIMEOUT_MS
    ('grpc.min_reconnect_backoff_ms', CONNECT_TIMEOUT_MS),
    ('grpc.max_reconnect_backoff_ms', 3000),
    ('grpc.dns_min_time_between_resolutions_ms', 1000),
    ('grpc.http2.initial_stream_window_size', 1 * MIB),
    ('grpc.http2.initial_connection_window_size', 2 * MIB),
    ('grpc.http2.bdp_probe', 0),
)
_BACKOFF = wait_exponential_jitter(multiplier=0.05, max=2.0, jitter=0.2)
_OVERLOAD = str(grpc.StatusCode.RESOURCE_EXHAUSTED)
_UNAVAILABLE = str(grpc.StatusCode.UNAVAILABLE)
_DEADLINE = 'DEADLINE_EXCEEDED'  # ``_code`` strips the ``StatusCode.`` prefix
_INTERNAL = str(grpc.StatusCode.INTERNAL)
#: The pool also raises RuntimeError: not initialized, or no server for the model.
_CALL_ERRORS: tuple[type[Exception], ...] = (*MODEL_CALL_ERRORS, RuntimeError)


async def open_pool(*, pool_size: int, max_concurrent: int) -> AsyncModelPool:
    """An initialized pool on the engine's address (one server: the router's single default)."""
    from src.clients.model_pool import AsyncModelPool

    pool = AsyncModelPool(
        url=frame_engine_url(),
        pool_size=pool_size,
        max_concurrent=max_concurrent,
        channel_options=ENGINE_CHANNEL_OPTIONS,
    )
    await pool.initialize()
    return pool


#: The readiness probe's budget. A probe the transport refuses (a GOAWAY on its channel, a reset
#: connection) is not the engine saying "not ready": it is asked again, on the next channel, up to
#: ``PROBE_ATTEMPTS`` times, ``wait_exponential`` apart (0.1 s, 0.2 s; tenacity,
#: https://tenacity.readthedocs.io/en/stable/#waiting-before-retrying). An engine that refuses
#: connections is judged in about 0.3 s; one that accepts and never answers in at most
#: ``PROBE_ATTEMPTS * PROBE_TIMEOUT_S`` plus the waits, 6.3 s.
PROBE_ATTEMPTS = 3
PROBE_TIMEOUT_S = 2.0
_PROBE_WAIT = wait_exponential(multiplier=0.1, max=0.5)
_PROBE_UNDELIVERED: tuple[type[Exception], ...] = MODEL_CALL_ERRORS


def _probe_again(exc: BaseException) -> bool:
    """A probe the transport lost is asked again; a refused sign-in never is."""
    return isinstance(exc, _PROBE_UNDELIVERED) and not note_refused_sign_in(exc)


PROBE_READY = 'ready'
#: Ready on a later attempt, after the transport refused an earlier one.
PROBE_RECOVERED = 'recovered'
#: The engine answered, and the answer was "not ready".
PROBE_NOT_READY = 'not_ready'
#: No attempt got an answer: the engine could not be asked.
PROBE_UNDELIVERED = 'undelivered'


@dataclass(frozen=True)
class Readiness:
    """What a readiness probe learned: ``outcome`` is one of the ``PROBE_*`` values, ``attempts``
    how many calls it took, ``code`` and ``error`` the last transport failure (empty when every
    attempt was answered)."""

    outcome: str
    attempts: int
    code: str = ''
    error: str = ''

    @property
    def ready(self) -> bool:
        return self.outcome in (PROBE_READY, PROBE_RECOVERED)


async def probe_ready(pool: AsyncModelPool, model: str = wire.MODEL_NAME) -> Readiness:
    """Whether the server says ``model`` (the engine by default) is ready, asked until it answers
    or the budget is spent."""
    attempts = 0
    answered = False
    failure: BaseException | None = None
    try:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_probe_again),
            wait=_PROBE_WAIT,
            stop=stop_after_attempt(PROBE_ATTEMPTS),
            sleep=RETRY_SLEEP,
            reraise=True,
        ):
            with attempt:
                attempts = attempt.retry_state.attempt_number
                answered = await pool.probe_model_ready(
                    model, channel=attempts - 1, timeout=PROBE_TIMEOUT_S
                )
    except _CALL_ERRORS as exc:  # RuntimeError among them: the pool is not open
        failure = exc
    if failure is not None:
        return Readiness(PROBE_UNDELIVERED, attempts, _status(failure) or '', str(failure))
    if not answered:
        return Readiness(PROBE_NOT_READY, attempts)
    return Readiness(PROBE_READY if attempts == 1 else PROBE_RECOVERED, attempts)


class EngineCallError(Exception):
    """The engine gave no answer for the image: down, failed, or still overloaded after the
    retries (``overloaded``), or refused this photo (``refused``: a repeat gives the same answer,
    so it is a verdict on the photo, not an outage)."""

    def __init__(
        self,
        message: str,
        *,
        overloaded: bool,
        code: str = 'NOT_GRPC',
        attempts: int = 1,
        refused: bool = False,
        budget_spent: bool = False,
        cause: str = '',
        waited_s: float = 0.0,
    ) -> None:
        self.overloaded = overloaded
        self.refused = refused
        #: The last attempt's gRPC code (``UNAVAILABLE``, ``INTERNAL``, ...), and how many attempts
        #: were made.
        self.code = code
        #: The code as ``tritonclient`` words it, the form :func:`~src.utils.retry.note_refused_sign_in` reads.
        self.status = f'StatusCode.{code}'
        self.attempts = attempts
        #: The caller's budget ended the retries (an overload that was still there, or a try that
        #: missed its deadline); ``cause`` is the engine's word for the overload (``slab``,
        #: ``budget``, ``in_flight``) and ``waited_s`` how long the call took in all.
        self.budget_spent = budget_spent
        self.cause = cause
        self.waited_s = waited_s
        super().__init__(message)

    @property
    def stage_timeout(self) -> str | None:
        """The stage-naming text of a spent budget (``stage=engine cause=slab attempts=22
        waited_s=30.1``), ``None`` for any other failure."""
        if not self.budget_spent:
            return None
        return (
            f'stage=engine cause={self.cause or "deadline"} attempts={self.attempts} '
            f'waited_s={self.waited_s:.1f}'
        )


@dataclass(frozen=True)
class EngineAnswer:
    """One image's answer: ``status`` is ``ok`` or the reason it was not decoded
    (:data:`src.domain.decode_route.PREP_STATUSES`); ``outputs`` holds the branch tensors."""

    status: str
    decode_route: str
    branches: dict[str, tuple[wire.BranchState, str]]
    outputs: dict[str, Any]

    @property
    def ok(self) -> bool:
        """Decoded, and every requested branch ran."""
        return self.status == wire.STATUS_OK and all(
            state == 'ok' for state, _ in self.branches.values()
        )


def _bytes_input(name: str, value: bytes) -> Any:
    from tritonclient.grpc import InferInput

    inp = InferInput(name, [1], 'BYTES')
    inp.set_data_from_numpy(np.array([value], dtype=np.object_))
    return inp


def source_document(photo: PhotoFile) -> str:
    """The text of the ``source`` input: the photo's key (the Rust form) and the size and
    ``imohash`` the engine checks the file against (``contracts/json/frame_engine_source_cases.json``)."""
    content = photo.content
    return json.dumps(
        {'imohash': content.imohash, 'key': rust_key(photo.key), 'size': content.size},
        sort_keys=True,
    )


def _photo_input(photo: bytes | PhotoFile) -> Any:
    """The encoded image as ``image``, or a file reference as ``source`` (the engine reads it)."""
    if isinstance(photo, PhotoFile):
        return _bytes_input(wire.SOURCE, source_document(photo).encode())
    return _bytes_input(wire.IMAGE, photo)


def _boxes_input(boxes: np.ndarray) -> Any:
    from tritonclient.grpc import InferInput

    rows = np.ascontiguousarray(boxes, np.float64).reshape(-1, 4)
    inp = InferInput(wire.BOXES, list(rows.shape), wire.INPUT_DATATYPES[wire.BOXES])
    inp.set_data_from_numpy(rows)
    return inp


def _text(result: Any, name: str) -> str:
    value = result.as_numpy(name)[0]
    return value.decode() if isinstance(value, bytes) else str(value)


def _answer(result: Any, plan: wire.EnginePlan, *, derived: bool) -> EngineAnswer:
    branches = wire.decode_branch_status(_text(result, engine_out.BRANCH_STATUS))
    outputs: dict[str, Any] = {}
    status = _text(result, engine_out.STATUS)
    if status == wire.STATUS_OK:
        for name in (
            engine_out.SIZE,
            engine_out.FRAME,
            *wire.expected_outputs(plan, derived=derived),
        ):
            value = result.as_numpy(name)
            if value is None:
                continue  # the branch that makes it failed; its branch_status says so
            outputs[name] = (
                [bytes(v) for v in value.reshape(-1)]
                if name
                in (engine_out.CROP_JPEGS, engine_out.DERIVATIVE_JPEGS, engine_out.DERIVED_NAMES)
                else value
            )
    return EngineAnswer(status, _text(result, engine_out.DECODE_ROUTE), branches, outputs)


def _status(exc: BaseException | None) -> str | None:
    from tritonclient.utils import InferenceServerException

    return exc.status() if isinstance(exc, InferenceServerException) else None


def _code(exc: BaseException | None) -> str:
    status = _status(exc)
    return status.removeprefix('StatusCode.') if status else 'NOT_GRPC'


def _count_retried(state: RetryCallState) -> None:
    outcome = state.outcome
    OP_ENGINE_CALL_FAILURES_TOTAL.labels(
        code=_code(outcome.exception() if outcome is not None else None), outcome='retried'
    ).inc()


def _lost_in_transit(exc: BaseException | None) -> bool:
    """An ``INTERNAL`` the transport or the gRPC library made (``Stream removed``, ``Received
    RST_STREAM with error code 1``, a flow-control violation): the call or its answer was lost
    with the stream, whatever the engine did with the photo. The engine's own ``INTERNAL``
    (the photo's failure) starts with :data:`wire.ENGINE_ERROR_PREFIX` and is not one."""
    from tritonclient.utils import InferenceServerException

    return (
        isinstance(exc, InferenceServerException)
        and exc.status() == _INTERNAL
        and not (exc.message() or '').startswith(wire.ENGINE_ERROR_PREFIX)
    )


def _refused(exc: BaseException | None) -> bool:
    """The engine answered and refused this photo: ``INVALID_ARGUMENT`` or the engine's own
    ``INTERNAL``. gRPC status-code guide (https://grpc.io/docs/guides/status-codes/): an
    ``INVALID_ARGUMENT`` is wrong "regardless of the state of the system", unlike ``UNAVAILABLE``
    and ``RESOURCE_EXHAUSTED``, which a retry later can clear. The same photo is refused again."""
    status = _status(exc)
    if status == str(grpc.StatusCode.INVALID_ARGUMENT):
        return True
    return status == _INTERNAL and not _lost_in_transit(exc)


def _retry_again(state: RetryCallState) -> bool:
    """Retry an overload (the deadline ends it), and ``RETRIES`` times an UNAVAILABLE engine or a
    call lost in transit.

    gRPC status-code guide (https://grpc.io/docs/guides/status-codes/): UNAVAILABLE "is most
    likely a transient condition, which can be corrected by retrying with a backoff" and "it is
    not always safe to retry non-idempotent operations"; this call is a pure function of the
    photo and the plan (nothing is stored by the engine), so any repeat is safe. INTERNAL is "for
    serious errors" and the engine's own is deterministic for the photo, so only the transport's
    is repeated (:func:`_lost_in_transit`)."""
    outcome = state.outcome
    exc = outcome.exception() if outcome is not None else None
    status = _status(exc)
    if status == _OVERLOAD:
        return True
    return (status == _UNAVAILABLE or _lost_in_transit(exc)) and state.attempt_number <= RETRIES


async def process(
    pool: AsyncModelPool,
    photo: bytes | PhotoFile,
    plan: wire.EnginePlan,
    boxes: np.ndarray | None = None,
    derived: wire.DerivedSpec | None = None,
    *,
    deadline_s: float | None = None,
) -> EngineAnswer:
    """The engine's answer for ``photo`` under ``plan``: the encoded image's bytes, or a file the
    engine reads by its key (:func:`source_document`).

    With ``derived`` the engine writes the photo's crops and thumbnails to the store and the
    answer's ``outputs`` hold ``derived_names`` (the names written) in place of ``crop_jpegs`` and
    ``derivative_jpegs``.

    ``deadline_s`` is the caller's whole budget for the call, tries and waits between them
    (:data:`SYNC_DEADLINE_SECONDS` for a request a person waits on; the default is
    :data:`DEADLINE_SECONDS`). No try is given longer than the time left.

    Raises:
        EngineCallError: no answer after the retries or within the budget (``overloaded`` when the
            last one was the overload status, ``budget_spent`` when the budget ended it).
    """
    budget = DEADLINE_SECONDS if deadline_s is None else deadline_s
    inputs = [_photo_input(photo), _bytes_input(wire.PLAN, plan.to_json().encode())]
    if boxes is not None:
        inputs.append(_boxes_input(boxes))
    if derived is not None:
        inputs.append(_bytes_input(wire.DERIVED, derived.to_json().encode()))
    attempts = 0
    started = time.monotonic()
    try:
        async for attempt in AsyncRetrying(
            retry=_retry_again,
            wait=_BACKOFF,
            stop=stop_before_delay(budget),
            sleep=RETRY_SLEEP,
            before_sleep=_count_retried,
            reraise=True,
        ):
            with attempt:
                attempts = attempt.retry_state.attempt_number
                left = budget - (time.monotonic() - started)
                result = await pool.infer(
                    wire.MODEL_NAME,
                    inputs,
                    [],
                    timeout=max(min(TIMEOUT_SECONDS, left), MIN_TRY_SECONDS),
                    retries=0,
                )
                return _answer(result, plan, derived=derived is not None)
    except _CALL_ERRORS as exc:
        raise engine_call_error(
            exc, attempts=attempts, waited_s=time.monotonic() - started
        ) from exc
    raise AssertionError('unreachable')  # pragma: no cover - AsyncRetrying always yields


_OVERLOAD_CAUSE = re.compile(r'overload: (\w+):')


def _overload_cause(message: str) -> str:
    """The engine's word for an overload: ``overload: slab: ...`` and ``overload: budget: ...``
    name the cause; ``overload: N requests in flight`` is ``in_flight``."""
    if found := _OVERLOAD_CAUSE.search(message):
        return found.group(1)
    return 'in_flight' if 'requests in flight' in message else 'overload'


def engine_call_error(exc: Exception, *, attempts: int, waited_s: float = 0.0) -> EngineCallError:
    """The :class:`EngineCallError` of the failure ``process`` gave up on after ``attempts`` and
    ``waited_s`` seconds. An overload still there at the end, or a try that missed its deadline,
    is the caller's budget spent."""
    code = _code(exc)
    note_refused_sign_in(exc)
    OP_ENGINE_CALL_FAILURES_TOTAL.labels(code=code, outcome='exhausted').inc()
    overloaded = _status(exc) == _OVERLOAD
    error = EngineCallError(
        str(exc),
        overloaded=overloaded,
        code=code,
        attempts=attempts,
        refused=_refused(exc),
        budget_spent=overloaded or code == _DEADLINE,
        cause=_overload_cause(str(exc)) if overloaded else '',
        waited_s=waited_s,
    )
    if error.budget_spent:
        logger.warning(
            'ingest_stage_timeout',
            stage='engine',
            cause=error.cause or 'deadline',
            code=code,
            attempts=attempts,
            waited_s=round(waited_s, 1),
        )
    return error


__all__ = [
    'DEADLINE_SECONDS',
    'ENGINE_CHANNEL_OPTIONS',
    'ENGINE_KEEPALIVE_TIME_MS',
    'PROBE_ATTEMPTS',
    'PROBE_NOT_READY',
    'PROBE_READY',
    'PROBE_RECOVERED',
    'PROBE_TIMEOUT_S',
    'PROBE_UNDELIVERED',
    'RETRIES',
    'SYNC_DEADLINE_SECONDS',
    'EngineAnswer',
    'EngineCallError',
    'Readiness',
    'open_pool',
    'probe_ready',
    'process',
    'source_document',
]
