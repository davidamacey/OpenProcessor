"""What an engine call that fails ends as, by what the engine said.

gRPC status-code guide (https://grpc.io/docs/guides/status-codes/): ``UNAVAILABLE`` is "most
likely a transient condition, which can be corrected by retrying with a backoff" and
``RESOURCE_EXHAUSTED`` a quota or load limit that clears; ``INVALID_ARGUMENT`` is a request that
is wrong whatever the state of the server, and ``INTERNAL`` is for "serious errors". The engine's
own ``INTERNAL`` (its details start with ``frame engine: ``) is the photo's own failure: a retry
cannot change it, so the photo fails at once with its reason instead of waiting as a transient
outage forever.
"""

from __future__ import annotations

from typing import Any

import grpc
import pytest
from tritonclient.utils import InferenceServerException

from src.clients import frame_engine
from src.domain import frame_engine_wire as wire
from src.services.curation import ingest_gpu_decode
from src.services.curation.ingest_models import (
    ERROR_KIND_DECODE_FAILED,
    ERROR_KIND_DETECTOR_INFER,
    ERROR_KIND_ENGINE_UNAVAILABLE,
    ERROR_KIND_TOO_LARGE,
)


PLAN = wire.EnginePlan(branches=(), crops='none')


def _failing_process(error: Exception) -> Any:
    async def process(*_a: Any, **_k: Any) -> Any:
        raise error

    return process


async def _call(monkeypatch: pytest.MonkeyPatch, error: Exception) -> Any:
    monkeypatch.setattr(frame_engine, 'process', _failing_process(error))
    return await ingest_gpu_decode.call_engine(object(), b'j', PLAN, caller='ingest')


def _grpc(code: grpc.StatusCode, message: str) -> InferenceServerException:
    return InferenceServerException(msg=message, status=str(code))


@pytest.mark.asyncio
async def test_the_engines_own_internal_error_fails_the_photo_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = _grpc(
        grpc.StatusCode.INTERNAL, f'{wire.ENGINE_ERROR_PREFIX}text line 2 has a singular map'
    )
    failure = await _call(monkeypatch, _engine_call_error(error))
    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_DETECTOR_INFER
    assert 'singular map' in failure.detail


@pytest.mark.asyncio
async def test_an_invalid_argument_fails_the_photo_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = _grpc(grpc.StatusCode.INVALID_ARGUMENT, 'the plan names no branch')
    failure = await _call(monkeypatch, _engine_call_error(error))
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_DETECTOR_INFER


@pytest.mark.parametrize(
    'error',
    [
        _grpc(grpc.StatusCode.UNAVAILABLE, 'connection refused'),
        _grpc(grpc.StatusCode.DEADLINE_EXCEEDED, 'deadline'),
        _grpc(grpc.StatusCode.RESOURCE_EXHAUSTED, 'device memory'),
        _grpc(grpc.StatusCode.INTERNAL, 'Received RST_STREAM with error code 1'),  # the transport
    ],
)
@pytest.mark.asyncio
async def test_an_outage_stays_transient(
    monkeypatch: pytest.MonkeyPatch, error: InferenceServerException
) -> None:
    failure = await _call(monkeypatch, _engine_call_error(error))
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_ENGINE_UNAVAILABLE


@pytest.mark.parametrize(
    ('status', 'kind'),
    [
        ('too_large', ERROR_KIND_TOO_LARGE),  # a file above OP_FRAME_ENGINE_MAX_MESSAGE_MIB
        ('huge', ERROR_KIND_TOO_LARGE),  # past the engine's pixel ceiling
        ('over_budget', ERROR_KIND_TOO_LARGE),  # more memory than one photo may hold
        ('corrupt', ERROR_KIND_DECODE_FAILED),
        ('decoder', ERROR_KIND_DECODE_FAILED),
    ],
)
def test_a_photo_the_engine_refuses_for_its_size_fails_as_too_large_not_as_unreadable(
    status: str, kind: str
) -> None:
    """A size refusal is the photo's own fault a retry cannot change, but it is not a damaged file: its
    kind lets a caller (the phone's upload) say so instead of calling a fine photo unreadable."""
    failure = ingest_gpu_decode.EngineFailure(
        status, f'the engine could not read the image: {status}'
    )
    assert ingest_gpu_decode.engine_failure_kind(failure) == kind


def _engine_call_error(error: InferenceServerException) -> frame_engine.EngineCallError:
    """What ``process`` raises once it has given up on ``error`` (the client's own retries are
    covered in ``test_frame_engine_client.py``)."""
    return frame_engine.engine_call_error(error, attempts=1)
