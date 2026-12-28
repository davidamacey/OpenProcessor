"""A caller can tell "try again in N ms" from "never" without reading text."""

from __future__ import annotations

import datetime as dt
import importlib
from typing import TYPE_CHECKING, Any

import grpc
import pytest
from openprocessor_vision import AsyncVisionClient, VisionClient, pb


if TYPE_CHECKING:
    from pathlib import Path

    from ._engine import Engine


@pytest.fixture
def errors() -> Any:
    # imported here: it needs google.rpc (googleapis-common-protos), and a module that cannot be
    # imported would end the whole collection, not these tests
    return importlib.import_module('openprocessor_vision.errors')


def _refusal(
    reason: str | None = None,
    *,
    domain: str = 'vision.openprocessor',
    after_ms: int | None = None,
) -> tuple[tuple[str, bytes], ...]:
    """The trailing metadata of a refusal with those details, as the engine sends it."""
    error_details = importlib.import_module('google.rpc.error_details_pb2')
    status = importlib.import_module('google.rpc.status_pb2').Status()
    if reason is not None:
        status.details.add().Pack(error_details.ErrorInfo(reason=reason, domain=domain))
    if after_ms is not None:
        hint = error_details.RetryInfo()
        hint.retry_delay.FromTimedelta(dt.timedelta(milliseconds=after_ms))
        status.details.add().Pack(hint)
    return (('grpc-status-details-bin', status.SerializeToString()),)


def _refused(engine: Engine, secret: Path) -> grpc.RpcError:
    with (
        VisionClient(engine.address, 'my-app', secret) as vision,
        pytest.raises(grpc.RpcError) as refused,
    ):
        vision.stub.Detect(pb.DetectRequest(), timeout=10)
    return refused.value


def test_a_busy_answer_gives_its_hint(errors: Any, engine: Engine, secret: Path) -> None:
    engine.refusal = (
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        _refusal('QUEUE_FULL', after_ms=750),
    )
    error = _refused(engine, secret)
    assert errors.reason_of(error) == 'QUEUE_FULL'
    assert errors.retry_after(error) == 0.75


@pytest.mark.asyncio
async def test_an_asyncio_error_reads_the_same(errors: Any, engine: Engine, secret: Path) -> None:
    engine.refusal = (
        grpc.StatusCode.UNAVAILABLE,
        _refusal('MODEL_LOADING', after_ms=2500),
    )
    async with AsyncVisionClient(engine.address, 'my-app', secret) as vision:
        with pytest.raises(grpc.aio.AioRpcError) as refused:
            await vision.stub.Detect(pb.DetectRequest(), timeout=10)
    assert errors.reason_of(refused.value) == 'MODEL_LOADING'
    assert errors.retry_after(refused.value) == 2.5


@pytest.mark.parametrize(
    ('code', 'reason'),
    [
        (grpc.StatusCode.RESOURCE_EXHAUSTED, 'MESSAGE_TOO_LARGE'),
        (grpc.StatusCode.RESOURCE_EXHAUSTED, None),
        (grpc.StatusCode.UNAUTHENTICATED, 'CREDENTIALS_REFUSED'),
        (grpc.StatusCode.INVALID_ARGUMENT, 'IMAGE_CORRUPT'),
        (grpc.StatusCode.DEADLINE_EXCEEDED, 'DEADLINE'),
        (grpc.StatusCode.INTERNAL, 'MODEL_ERROR'),
        (grpc.StatusCode.UNIMPLEMENTED, None),
    ],
)
def test_without_a_hint_a_refusal_is_final(
    errors: Any, engine: Engine, secret: Path, code: grpc.StatusCode, reason: str | None
) -> None:
    engine.refusal = (code, _refusal(reason) if reason else ())
    error = _refused(engine, secret)
    assert errors.reason_of(error) == reason
    assert errors.retry_after(error) is None


@pytest.mark.parametrize(
    'code', [grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.INTERNAL, grpc.StatusCode.UNKNOWN]
)
def test_a_call_the_transport_lost_may_be_sent_again(
    errors: Any, engine: Engine, secret: Path, code: grpc.StatusCode
) -> None:
    engine.refusal = (code, ())
    error = _refused(engine, secret)
    assert errors.reason_of(error) is None
    assert errors.retry_after(error) == 0.25


def test_an_engine_that_is_not_there_may_be_tried_again(
    errors: Any, engine: Engine, secret: Path
) -> None:
    engine.stop()
    error = _refused(engine, secret)
    assert error.code() == grpc.StatusCode.UNAVAILABLE
    assert errors.retry_after(error) == 0.25


def test_another_domains_reason_is_not_the_engines(
    errors: Any, engine: Engine, secret: Path
) -> None:
    engine.refusal = (
        grpc.StatusCode.PERMISSION_DENIED,
        _refusal('QUEUE_FULL', domain='a.proxy.example'),
    )
    assert errors.reason_of(_refused(engine, secret)) is None


def test_details_that_cannot_be_read_are_no_details(
    errors: Any, engine: Engine, secret: Path
) -> None:
    engine.refusal = (
        grpc.StatusCode.NOT_FOUND,
        (('grpc-status-details-bin', b'\xff\xff\xff'),),
    )
    error = _refused(engine, secret)
    assert errors.reason_of(error) is None
    assert errors.retry_after(error) is None
