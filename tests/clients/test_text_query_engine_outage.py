"""A text query whose engine call fails in any way is answered with a 503 that says to try again.

An engine that restarts refuses new calls, cuts the ones in flight and answers "not ready" in between; each of
them is a different gRPC code. The engine here is a real gRPC server that ends the call with that code.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import grpc
import numpy as np
import pytest
from _default_record import DEFAULT_RECORD
from _full_app import full_app
from clients._engine_server import CLIP_TEXT, PE_TEXT, Running
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.app import lifespan
from src.clients.model_client_manager import ModelClientManager
from src.clients.pe_encoder import PEEncoder
from src.config.project_context import bind_project
from src.config.settings import ServedModels
from src.core.db_session import get_db
from src.routers.core_binding import bind_core
from src.routers.curation import library_search
from src.routers.curation._project_deps import bind_path_project
from src.services import inference, sync_model
from src.services.inference import InferenceService
from src.services.library import search
from src.services.library.scope import require_library
from src.services.models import residency


if TYPE_CHECKING:
    from collections.abc import Iterator

#: Every code a call can end with, but the deadline (504, tests/test_frame_engine_sync_deadline.py) and OK.
CODES = [
    c for c in grpc.StatusCode if c not in (grpc.StatusCode.OK, grpc.StatusCode.DEADLINE_EXCEEDED)
]
REFUSALS = (grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED)
LIBRARY_SEARCH = '/curation/projects/default/library/search'


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Iterator[FastAPI]:
    async def no_session() -> Any:
        yield None

    async def nothing_off() -> frozenset[str]:
        return frozenset()

    sync_model._model_client.cache_clear()
    monkeypatch.setattr(residency, 'turned_off', nothing_off)
    monkeypatch.setattr(
        'src.services.clip_text_encoder.clip_text_tokens', lambda _q: np.zeros((1, 77), np.int64)
    )
    app = full_app()
    app.dependency_overrides[get_db] = no_session
    app.dependency_overrides[bind_core] = lambda: None
    yield app
    ModelClientManager.close_sync_clients()
    sync_model._model_client.cache_clear()


def _encoder() -> PEEncoder:
    encoder = PEEncoder()
    encoder._text_tokenizer = lambda queries: np.ones((len(queries), 4), dtype=np.int64)
    return encoder


def _call_ends_with(engine: Running, code: grpc.StatusCode) -> None:
    for model in (CLIP_TEXT, PE_TEXT):
        engine.engine.states[model] = 'READY'
        engine.engine.infer_error[model] = (code, 'the engine is stopping')


def _ask(app: FastAPI, path: str, text: str) -> Any:
    """``text`` is to be new in each test: an answer another test cached must not stand in."""
    client = TestClient(app, raise_server_exceptions=False)
    asked = {'text': text}
    if path == '/embed/text':
        return client.post(path, json=asked)
    return client.post(path, params=asked)


def _assert_try_again(answer: Any, code: grpc.StatusCode) -> None:
    assert answer.status_code == 503, answer.text
    if code in REFUSALS:
        assert answer.json()['detail']['error'] == 'engine_credentials_refused'
    else:
        assert 'retry shortly' in answer.json()['detail']
        assert int(answer.headers['Retry-After']) > 0


@pytest.mark.parametrize('code', CODES, ids=lambda c: c.name)
@pytest.mark.parametrize('encoder', ['mobileclip', 'pe'])
@pytest.mark.parametrize('path', ['/embed/text', '/search/text'])
def test_a_core_text_route_answers_503_for_every_engine_failure(
    app: FastAPI,
    engine: Running,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    encoder: str,
    code: grpc.StatusCode,
) -> None:
    monkeypatch.setattr(ServedModels, 'CORE_ENCODER', encoder)
    monkeypatch.setattr('src.services.inference._pe_text_encoder', _encoder_ready)
    _call_ends_with(engine, code)
    _assert_try_again(_ask(app, path, f'a car {encoder} {code.name}'), code)


@pytest.mark.parametrize('code', CODES, ids=lambda c: c.name)
@pytest.mark.parametrize('model', [CLIP_TEXT, PE_TEXT])
def test_the_library_search_answers_503_for_every_engine_failure(
    app: FastAPI,
    engine: Running,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    code: grpc.StatusCode,
) -> None:
    space: Any = SimpleNamespace(text_model=model, space_key='frame')

    async def enabled() -> None: ...

    async def bound() -> Any:
        with bind_project(DEFAULT_RECORD):
            yield

    async def encode_the_words(_session: Any, _project: Any, q: Any, encoder: Any) -> Any:
        # the one step of a search by words that calls the engine, before any database read
        return await search.encode_query_text(encoder.get(space), encoder.executor, q.q, space)

    monkeypatch.setattr(library_search, 'require_search_enabled', enabled)
    monkeypatch.setattr(library_search, 'current_project_id', lambda: None)  # no stored project
    monkeypatch.setattr(search, 'search_library', encode_the_words)
    app.dependency_overrides[bind_path_project] = bound
    app.dependency_overrides[require_library] = lambda: None
    app.state.pe_encoder = _encoder()
    _call_ends_with(engine, code)
    client = TestClient(app, raise_server_exceptions=False)
    answer = client.get(LIBRARY_SEARCH, params={'q': 'a car'})
    _assert_try_again(answer, code)


@pytest.mark.parametrize('warm', [True, False], ids=['after a query', 'first query of the process'])
@pytest.mark.parametrize('encoder', ['mobileclip', 'pe'])
@pytest.mark.parametrize('path', ['/embed/text', '/search/text'])
def test_a_core_text_route_answers_503_while_no_engine_listens(
    app: FastAPI,
    engine: Running,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    encoder: str,
    warm: bool,
) -> None:
    monkeypatch.setattr(ServedModels, 'CORE_ENCODER', encoder)
    monkeypatch.setattr(PEEncoder, '_load_tokenizer', lambda _self: _encoder()._text_tokenizer)
    for model in (CLIP_TEXT, PE_TEXT):
        engine.engine.states[model] = 'READY'
    inference._pe_text_encoder.cache_clear()
    try:
        if warm:
            InferenceService().encode_text(f'before {path} {encoder}')
        engine.server.stop(0).wait()
        _assert_try_again(_ask(app, path, f'{encoder} {warm}'), grpc.StatusCode.UNAVAILABLE)
    finally:
        inference._pe_text_encoder.cache_clear()


def test_an_engine_that_stops_between_the_call_and_the_question_is_a_503(
    app: FastAPI, engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine answers "not ready", and the question whether the model is loaded finds no engine."""
    monkeypatch.setattr(ServedModels, 'CORE_ENCODER', 'mobileclip')

    engine.engine.ready_error[CLIP_TEXT] = (grpc.StatusCode.UNAVAILABLE, 'Socket closed')
    client = TestClient(app, raise_server_exceptions=False)
    answer = client.post('/embed/text', json={'text': 'a car not ready'})
    _assert_try_again(answer, grpc.StatusCode.UNAVAILABLE)


@pytest.mark.parametrize('code', CODES, ids=lambda c: c.name)
def test_the_api_starts_when_the_engine_drops_the_warm_up_query(
    engine: Running, monkeypatch: pytest.MonkeyPatch, code: grpc.StatusCode
) -> None:
    monkeypatch.setattr(PEEncoder, '_load_tokenizer', lambda _self: _encoder()._text_tokenizer)
    _call_ends_with(engine, code)
    app = FastAPI()
    try:
        lifespan._warm_pe_encoder(app)
    finally:
        ModelClientManager.close_sync_clients()
    assert app.state.pe_encoder.text_model == PE_TEXT


def _encoder_ready() -> PEEncoder:
    encoder = _encoder()
    encoder.warm_text_encoder()
    return encoder
