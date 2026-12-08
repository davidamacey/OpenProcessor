"""Sync Triton calls carry a client deadline; a missed deadline answers 504, never a retry."""

from __future__ import annotations

from typing import Any

import grpc
import pytest
from fastapi.testclient import TestClient
from tritonclient.utils import InferenceServerException

from src.clients.triton_deadline import (
    TRITON_SYNC_CLIENT_TIMEOUT_S,
    ainfer_with_deadline,
    infer_with_deadline,
)
from src.utils.retry import TritonDeadlineError, retry_sync


class _Hung:
    """Answers like tritonclient when ``client_timeout`` elapses; waits forever without one."""

    def __init__(self) -> None:
        self.calls: list[float | None] = []

    def infer(self, *_args, **kwargs):
        client_timeout = kwargs.get('client_timeout')
        self.calls.append(client_timeout)
        if client_timeout is None:
            raise AssertionError('infer called without client_timeout (waits forever)')
        raise InferenceServerException(
            msg='Deadline Exceeded', status=str(grpc.StatusCode.DEADLINE_EXCEEDED)
        )


class _Fast:
    def infer(self, *_args, **kwargs):
        assert kwargs['client_timeout'] == TRITON_SYNC_CLIENT_TIMEOUT_S
        return 'ok'


def test_a_hung_call_raises_the_deadline_error_without_retrying() -> None:
    client = _Hung()
    with pytest.raises(TritonDeadlineError):
        retry_sync(infer_with_deadline, client, 'm', [], [], max_retries=3, base_delay=0)
    assert client.calls == [TRITON_SYNC_CLIENT_TIMEOUT_S]


def test_a_fast_call_succeeds() -> None:
    assert infer_with_deadline(_Fast(), 'm', [], []) == 'ok'


@pytest.mark.asyncio
async def test_the_async_twin_raises_the_deadline_error() -> None:
    class Aio:
        async def infer(self, *_args, **kwargs):
            assert kwargs['client_timeout'] == TRITON_SYNC_CLIENT_TIMEOUT_S
            raise InferenceServerException(
                msg='Deadline Exceeded', status=str(grpc.StatusCode.DEADLINE_EXCEEDED)
            )

    with pytest.raises(TritonDeadlineError):
        await ainfer_with_deadline(Aio(), 'm', [], [])


def test_the_route_answers_504(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.main import app
    from src.services.inference import InferenceService

    def hung(*_a, **_k):
        infer_with_deadline(_Hung(), 'm', [], [])

    monkeypatch.setattr(InferenceService, 'encode_text', hung)
    response = TestClient(app).post('/embed/text', json={'text': 'a red car'})
    assert response.status_code == 504
    assert response.json()['error_type'] == 'TritonDeadlineError'


def _core_routes_without_a_database(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The app with the core binding and the database session stubbed: the failures under test
    happen before either is used."""
    from src.core.db_session import get_db
    from src.main import app
    from src.routers.core_binding import bind_core

    async def no_session():
        yield None

    monkeypatch.setitem(app.dependency_overrides, bind_core, lambda: None)
    monkeypatch.setitem(app.dependency_overrides, get_db, no_session)
    return TestClient(app, raise_server_exceptions=False)


def test_the_text_search_route_answers_504(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.inference import InferenceService

    def hung(*_a, **_k):
        infer_with_deadline(_Hung(), 'm', [], [])

    monkeypatch.setattr(InferenceService, 'encode_text', hung)
    response = _core_routes_without_a_database(monkeypatch).post(
        '/search/text', params={'text': 'a red car'}
    )
    assert response.status_code == 504
    assert response.json()['error_type'] == 'TritonDeadlineError'


def _image_search_with(monkeypatch: pytest.MonkeyPatch, error: Exception) -> TestClient:
    from src.services import engine_inference

    async def failing(*_a: Any, **_k: Any):
        raise error

    monkeypatch.setattr(engine_inference, 'encode_image', failing)
    return _core_routes_without_a_database(monkeypatch)


def _post_image(client: TestClient):
    return client.post('/search/image', files={'image': ('q.jpg', b'x', 'image/jpeg')})


def test_the_image_search_route_answers_504(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _image_search_with(monkeypatch, TritonDeadlineError('Deadline Exceeded'))
    response = _post_image(client)
    assert response.status_code == 504
    assert response.json()['error_type'] == 'TritonDeadlineError'


def test_the_image_search_route_answers_503_with_retry_after_when_the_engine_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.exceptions import EngineUnavailableError

    client = _image_search_with(monkeypatch, EngineUnavailableError('not ready'))
    response = _post_image(client)
    assert response.status_code == 503
    assert response.json()['code'] == 'engine_unavailable'
    assert 'Retry-After' in response.headers
