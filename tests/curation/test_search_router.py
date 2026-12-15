"""Tests for ``GET /curation/projects/{project}/search/text`` and ``.../search/similar``.

Mounts the real curation router with the PE text encoder and the database reads stubbed (the
database session dependency yields nothing; ``search_fakes`` answers the reads), matching this
repo's convention of keeping router-level tests independent of the heavy ML stack and of a database.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.db.repos.vector_search import Hit, Subject
from tests._fake_args import fastapi_app, stub_attr
from tests.curation import search_fakes


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PE_DIM = 4
TEXT = '/curation/projects/default/search/text'
SIMILAR = '/curation/projects/default/search/similar'
CROP = '11111111111141118111111111111111'
SPACE = 'pe_core_l14_336_v1'


class _Client(TestClient):
    """The test client with the fakes its fixture hangs on it."""

    fake_encoder: Any
    calls: search_fakes.SearchCalls


def _fake_pe_encoder(ready: bool = True) -> MagicMock:
    enc = MagicMock()
    enc.text_ready = ready
    enc.ensure_text_ready = MagicMock(return_value=ready)
    enc.text_model = 'pe_text_encoder'
    vec = np.zeros((1, PE_DIM), dtype=np.float32)
    vec[0, 0] = 1.0
    enc.encode_text = MagicMock(return_value=vec)
    return enc


@pytest.fixture
def app_client(monkeypatch: pytest.MonkeyPatch) -> _Client:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router

    monkeypatch.setenv('OP_SEMANTIC_SEARCH_ENABLED', 'true')
    calls = search_fakes.install(monkeypatch)
    calls.stored[1] = '[0.5,0.5,0.5,0.5]'

    async def no_database() -> AsyncIterator[None]:
        yield None

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.state.pe_encoder = _fake_pe_encoder()
    app.dependency_overrides[get_db] = no_database
    client = _Client(app)
    client.fake_encoder = app.state.pe_encoder
    client.calls = calls
    return client


def test_search_text_disabled_returns_400(monkeypatch: pytest.MonkeyPatch, app_client: _Client):
    monkeypatch.setenv('OP_SEMANTIC_SEARCH_ENABLED', 'false')
    resp = app_client.get(TEXT, params={'q': 'white pickup truck'})
    assert resp.status_code == 400
    assert 'OP_SEMANTIC_SEARCH_ENABLED' in resp.json()['detail']


def test_search_text_is_on_when_the_flag_is_unset(
    monkeypatch: pytest.MonkeyPatch, app_client: _Client
):
    # A fresh install sets nothing: text search must answer, not 400 (#371).
    monkeypatch.delenv('OP_SEMANTIC_SEARCH_ENABLED', raising=False)
    assert app_client.get(TEXT, params={'q': 'white pickup truck'}).status_code == 200


@pytest.mark.parametrize('off', ['0', 'false'])
def test_search_text_explicit_off_still_returns_400(
    monkeypatch: pytest.MonkeyPatch, app_client: _Client, off: str
):
    monkeypatch.setenv('OP_SEMANTIC_SEARCH_ENABLED', off)
    assert app_client.get(TEXT, params={'q': 'white pickup truck'}).status_code == 400


def test_search_text_encoder_not_ready_returns_503(app_client: _Client):
    app_client.fake_encoder.ensure_text_ready.return_value = False
    resp = app_client.get(TEXT, params={'q': 'white pickup truck'})
    assert resp.status_code == 503
    assert "text model 'pe_text_encoder'" in resp.json()['detail']


def test_search_text_happy_path(app_client: _Client):
    app_client.calls.answer(SPACE, Hit(3, 0.17))
    resp = app_client.get(TEXT, params={'q': 'white pickup truck', 'page': 1, 'page_size': 30})
    assert resp.status_code == 200
    body = resp.json()
    assert (body['total'], body['page'], body['page_size']) == (1, 1, 30)
    (item,) = body['items']
    assert item['crop_id'] == 'crop-3'
    assert item['semantic_score'] == pytest.approx(0.83)
    app_client.fake_encoder.encode_text.assert_called_once_with(['white pickup truck'])


def test_search_text_min_score_filters_results(app_client: _Client):
    app_client.calls.answer(SPACE, Hit(1, 0.1), Hit(2, 0.9))
    body = app_client.get(TEXT, params={'q': 'red sedan', 'min_score': 0.5}).json()
    assert body['total'] == 1
    assert body['items'][0]['crop_id'] == 'crop-1'


def test_search_text_empty_query_string_rejected(app_client: _Client):
    assert app_client.get(TEXT, params={'q': ''}).status_code == 422


def test_search_text_no_hits_returns_empty(app_client: _Client):
    resp = app_client.get(TEXT, params={'q': 'nonexistent thing'})
    assert resp.status_code == 200
    assert resp.json() == {
        'items': [],
        'total': 0,
        'page': 1,
        'page_size': 30,
        'unembedded_in_scope': 0,
        'space': SPACE,
        'fuse': [],
    }


def test_search_text_a_filter_that_has_not_moved_is_400(app_client: _Client, monkeypatch):
    from src.db.queries.item_filter.registry import PENDING

    monkeypatch.setitem(PENDING, 'projections', ('viz_box',))  # a family held back by its lane
    resp = app_client.get(TEXT, params={'q': 'truck', 'viz_box': '0,0,1,1'})
    assert resp.status_code == 400
    assert 'viz_box' in resp.text


def test_search_text_503_hides_the_exception_text(
    app_client: _Client, monkeypatch: pytest.MonkeyPatch
):
    from src.services.curation import semantic_search_run

    async def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError('secret-host:5432 refused')

    monkeypatch.setattr(semantic_search_run, 'search_space', boom)
    resp = app_client.get(TEXT, params={'q': 'truck'})
    assert resp.status_code == 503
    assert 'secret-host' not in resp.text


# =============================================================================
# GET /search/similar
# =============================================================================


def test_search_similar_disabled_returns_400(monkeypatch: pytest.MonkeyPatch, app_client: _Client):
    monkeypatch.setenv('OP_SEMANTIC_SEARCH_ENABLED', 'false')
    resp = app_client.get(SIMILAR, params={'crop_id': CROP})
    assert resp.status_code == 400
    assert 'OP_SEMANTIC_SEARCH_ENABLED' in resp.json()['detail']


def test_search_similar_needs_no_encoder(app_client: _Client):
    stub_attr(fastapi_app(app_client).state, 'pe_encoder', None)
    assert app_client.get(SIMILAR, params={'crop_id': CROP}).status_code == 200


def test_search_similar_happy_path(app_client: _Client):
    app_client.calls.answer(SPACE, Hit(3, 0.1))
    resp = app_client.get(SIMILAR, params={'crop_id': CROP})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        'items',
        'total',
        'page',
        'page_size',
        'unembedded_in_scope',
        'space',
        'fuse',
        'source_thumbnail_url',
    }
    assert body['items'][0]['semantic_score'] == pytest.approx(0.9)
    assert f'/crops/{CROP}/thumbnail?v=5&c=abcdefabcdef' in body['source_thumbnail_url']
    text = app_client.get(TEXT, params={'q': 'truck'}).json()
    # the same envelope, and the source picture only a search from a crop has
    assert set(text) == set(body) - {'source_thumbnail_url'}


def test_search_similar_unknown_crop_404(app_client: _Client):
    app_client.calls.subject = None
    resp = app_client.get(SIMILAR, params={'crop_id': CROP})
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'not_found'


def test_search_similar_unembedded_409(app_client: _Client):
    app_client.calls.stored.clear()
    resp = app_client.get(SIMILAR, params={'crop_id': CROP})
    assert resp.status_code == 409
    assert resp.json()['detail']['error'] == 'crop_not_embedded'


def test_search_similar_unknown_project_404(app_client: _Client):
    resp = app_client.get('/curation/projects/nope/search/similar', params={'crop_id': CROP})
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'project_not_found'


def test_search_similar_503_hides_the_exception_text(
    app_client: _Client, monkeypatch: pytest.MonkeyPatch
):
    from src.services.curation import semantic_search_run

    async def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError('secret-host:5432 refused')

    monkeypatch.setattr(semantic_search_run, 'search_space', boom)
    resp = app_client.get(SIMILAR, params={'crop_id': CROP})
    assert resp.status_code == 503
    assert 'secret-host' not in resp.text


def test_search_similar_requires_crop_id(app_client: _Client):
    assert app_client.get(SIMILAR).status_code == 422


# =============================================================================
# target=item|box (#402)
# =============================================================================


@pytest.mark.parametrize('target', ['frame', 'boxes', ''])
def test_search_text_unknown_target_is_422(app_client: _Client, target: str):
    assert app_client.get(TEXT, params={'q': 'wheel', 'target': target}).status_code == 422


def test_search_text_box_target_returns_the_matched_box(app_client: _Client):
    app_client.calls.answer('pe_core_l14_336_v1', Hit(3, 0.3, 'b1', False))
    resp = app_client.get(TEXT, params={'q': 'wheel', 'target': 'box'})
    assert resp.status_code == 200
    item = resp.json()['items'][0]
    assert item['matched_box_id'] == 'b1'
    assert item['matched_box_stale'] is False


def test_search_text_item_target_omits_the_matched_box(app_client: _Client):
    app_client.calls.answer(SPACE, Hit(3, 0.3))
    item = app_client.get(TEXT, params={'q': 'wheel'}).json()['items'][0]
    assert 'matched_box_id' not in item


def test_search_similar_unknown_box_404(app_client: _Client):
    app_client.calls.subject = Subject(1, None, 'abcdefabcdef', 5)
    resp = app_client.get(SIMILAR, params={'crop_id': CROP, 'box_id': 'b9'})
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'box_not_found'


def test_search_similar_box_without_vector_409(app_client: _Client):
    app_client.calls.subject = Subject(1, 9, 'abcdefabcdef', 5)
    resp = app_client.get(SIMILAR, params={'crop_id': CROP, 'box_id': 'b1', 'target': 'box'})
    assert resp.status_code == 409
    assert resp.json()['detail']['error'] == 'box_not_embedded'
