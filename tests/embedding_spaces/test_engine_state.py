"""A model the frame engine is still loading is "loading", never "not installed"; the read is fresh."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.embedding_spaces import EmbeddingSpaceError
from src.routers.curation._project_deps import install_project_exception_handlers
from src.services.embedding_spaces import engine_state
from src.services.models import model_control
from src.utils.upstream_errors import UpstreamError


NAMES = ['mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder']


def _index(*states: str, reason: str = '') -> list[dict[str, Any]]:
    return [
        {'name': n, 'version': '1', 'state': s, 'reason': reason}
        for n, s in zip(NAMES, states, strict=True)
    ]


def _serve(monkeypatch: pytest.MonkeyPatch, answers: list[Any]) -> list[int]:
    """The frame engine answers each call with the next item (an exception is raised); counts the calls."""
    calls: list[int] = []

    async def index(_self: object) -> list[dict[str, Any]]:
        calls.append(1)
        answer = answers[min(len(calls), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)
    return calls


@pytest.mark.asyncio
async def test_ready_models_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: ready models pass
    _serve(monkeypatch, [_index('READY', 'READY')])
    await engine_state.require_loaded(NAMES)


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['LOADING', 'UNLOADING'])
async def test_a_model_that_is_loading_is_not_reported_as_not_installed(
    monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    _serve(monkeypatch, [_index('READY', state)])
    with pytest.raises(EmbeddingSpaceError) as err:
        await engine_state.require_loaded(NAMES)
    assert err.value.code == 'embedding_model_loading'
    assert err.value.status == 503
    assert err.value.retry_after == engine_state.RETRY_AFTER_S
    assert 'not installed' not in err.value.detail
    assert NAMES[1] in err.value.detail


@pytest.mark.asyncio
async def test_a_failed_load_is_unavailable_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, [_index('READY', 'UNAVAILABLE', reason='failed to load')])
    with pytest.raises(EmbeddingSpaceError) as err:
        await engine_state.require_loaded(NAMES)
    assert err.value.code == 'embedding_model_unavailable'
    assert 'failed to load' in err.value.detail
    assert err.value.retry_after is None


@pytest.mark.asyncio
async def test_a_model_not_in_the_repository_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, [[]])
    with pytest.raises(EmbeddingSpaceError) as err:
        await engine_state.require_loaded(NAMES)
    assert err.value.code == 'embedding_model_unavailable'
    assert 'MISSING' in err.value.detail


@pytest.mark.asyncio
async def test_an_unreachable_frame_engine_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, [UpstreamError('frame_engine', 'engine_unavailable')])
    with pytest.raises(EmbeddingSpaceError) as err:
        await engine_state.require_loaded(NAMES)
    assert (err.value.code, err.value.status) == ('embedding_model_unavailable', 503)


@pytest.mark.asyncio
async def test_every_call_reads_the_server_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """No cache: the first answer says loading, the second says READY, the second call passes."""
    calls = _serve(monkeypatch, [_index('LOADING', 'LOADING'), _index('READY', 'READY')])
    with pytest.raises(EmbeddingSpaceError):
        await engine_state.require_loaded(NAMES)
    await engine_state.require_loaded(NAMES)
    assert len(calls) == 2


def test_the_refusal_carries_retry_after_on_the_wire() -> None:
    app = FastAPI()
    install_project_exception_handlers(app)

    @app.get('/loading')
    async def loading() -> None:
        raise EmbeddingSpaceError(
            'embedding_model_loading', 'still loading', status=503, retry_after=15
        )

    @app.get('/plain')
    async def plain() -> None:
        raise EmbeddingSpaceError('embedding_space_exists', 'exists')

    client = TestClient(app)
    answer = client.get('/loading')
    assert answer.status_code == 503
    assert answer.headers['Retry-After'] == '15'
    assert answer.json() == {
        'detail': {'error': 'embedding_model_loading', 'message': 'still loading'}
    }
    assert 'Retry-After' not in client.get('/plain').headers


@pytest.fixture
def on_demand(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'true')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'yolo11_small_trt_end2end')
    loaded: list[list[str]] = []

    async def load(names: Any) -> None:
        loaded.append(list(names))

    monkeypatch.setattr(engine_state, 'load_unloaded_models', load)
    return loaded


@pytest.mark.asyncio
async def test_an_unloaded_model_is_loaded_when_on_demand_is_on(
    monkeypatch: pytest.MonkeyPatch, on_demand: list[list[str]]
) -> None:
    _serve(monkeypatch, [_index('READY', 'UNAVAILABLE', reason='unloaded')])
    await engine_state.require_loaded(NAMES)
    assert on_demand == [[NAMES[1]]]


@pytest.mark.asyncio
async def test_an_unloaded_model_refuses_when_on_demand_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PE is the active family here (``OP_CORE_ENCODER`` defaults to pe): its models are preloaded, so one
    that is not READY is a fault, not something to load."""
    monkeypatch.delenv('OP_MODEL_ON_DEMAND', raising=False)
    names = ['pe_image_encoder', 'pe_text_encoder']
    index = [
        {'name': 'pe_image_encoder', 'version': '1', 'state': 'READY', 'reason': ''},
        {'name': 'pe_text_encoder', 'version': '1', 'state': 'UNAVAILABLE', 'reason': 'unloaded'},
    ]
    _serve(monkeypatch, [index])
    with pytest.raises(EmbeddingSpaceError):
        await engine_state.require_loaded(names)


@pytest.mark.asyncio
async def test_the_inactive_family_is_loaded_even_when_on_demand_is_off(
    monkeypatch: pytest.MonkeyPatch, on_demand: list[list[str]]
) -> None:
    """MobileCLIP is the inactive family under the default ``OP_CORE_ENCODER=pe``: a default install does not
    preload it, so choosing it loads it whatever ``OP_MODEL_ON_DEMAND`` says."""
    monkeypatch.delenv('OP_MODEL_ON_DEMAND', raising=False)
    monkeypatch.delenv('OP_MODEL_PRELOAD', raising=False)
    _serve(monkeypatch, [_index('UNAVAILABLE', 'UNAVAILABLE', reason='unloaded')])
    await engine_state.require_loaded(NAMES)
    assert on_demand == [NAMES]


@pytest.mark.asyncio
async def test_an_inactive_model_that_is_loading_still_answers_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_MODEL_ON_DEMAND', raising=False)
    _serve(monkeypatch, [_index('READY', 'LOADING')])
    with pytest.raises(EmbeddingSpaceError) as err:
        await engine_state.require_loaded(NAMES)
    assert err.value.code == 'embedding_model_loading'


@pytest.mark.asyncio
async def test_missing_and_failed_models_refuse_even_on_demand(
    monkeypatch: pytest.MonkeyPatch, on_demand: list[list[str]]
) -> None:
    _serve(monkeypatch, [_index('READY', 'UNAVAILABLE', reason='failed to load')])
    with pytest.raises(EmbeddingSpaceError):
        await engine_state.require_loaded(NAMES)
    _serve(monkeypatch, [[]])
    with pytest.raises(EmbeddingSpaceError):
        await engine_state.require_loaded(NAMES)
    assert on_demand == []
