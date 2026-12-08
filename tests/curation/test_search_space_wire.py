"""The search wire names the space it searched and can fuse several (ES-C3).

``space`` picks a live space of the target (default: its primary) and is echoed; ``fuse`` adds
spaces whose rankings are merged by reciprocal rank fusion; each item says which space its
``semantic_score`` was measured in (``score_space``).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from _embedding_registry_fake import default_space, new_space
from fastapi import FastAPI

from src.db.repos.vector_search import Hit
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.schemas.curation.search_target import SearchTarget
from src.services.curation import semantic_search, semantic_search_run
from tests.curation import search_fakes


OTHER = new_space(Target.ITEM, 'mobileclip2_s2', text_model='pe_text_encoder')
DEFAULT_KEY = default_space(Target.ITEM).space_key


def _encoder() -> MagicMock:
    enc = MagicMock()
    enc.text_model = 'pe_text_encoder'
    enc.ensure_text_ready = MagicMock(return_value=True)
    enc.encode_text = MagicMock(return_value=np.ones((1, 4), dtype=np.float32))
    return enc


async def _text(**kwargs: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        'session': object(),
        'pe_encoder': _encoder(),
        'executor': None,
        'query': 'q',
        'page': 1,
        'page_size': 10,
    }
    return await semantic_search.semantic_text_search(**{**args, **kwargs})


@pytest.mark.asyncio
async def test_the_default_answer_echoes_the_primary_space_and_marks_each_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = search_fakes.install(monkeypatch)
    calls.answer(DEFAULT_KEY, Hit(1, 0.1))
    result = await _text()
    assert (result['space'], result['fuse']) == (DEFAULT_KEY, [])
    assert [(i['crop_id'], i['semantic_score'], i['score_space']) for i in result['items']] == [
        ('crop-1', pytest.approx(0.9), DEFAULT_KEY)
    ]


@pytest.mark.asyncio
async def test_a_named_space_is_searched_and_echoed(
    embedding_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedding_registry.add(OTHER)
    calls = search_fakes.install(monkeypatch)
    calls.answer(OTHER.space_key, Hit(1, 0.2))
    result = await _text(space_key=OTHER.space_key)
    assert calls.spaces_searched == [OTHER.space_key]
    assert (result['space'], result['items'][0]['score_space']) == (OTHER.space_key,) * 2


@pytest.mark.asyncio
async def test_an_unknown_space_is_a_404_not_an_empty_page(monkeypatch: pytest.MonkeyPatch) -> None:
    search_fakes.install(monkeypatch)
    with pytest.raises(EmbeddingSpaceError) as excinfo:
        await _text(space_key='nope_v9')
    assert (excinfo.value.status, excinfo.value.code) == (404, 'embedding_space_not_found')


@pytest.mark.asyncio
async def test_fusing_two_spaces_ranks_by_rrf_in_one_transaction(
    embedding_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedding_registry.add(OTHER)
    calls = search_fakes.install(monkeypatch)
    calls.unembedded = 3
    # primary ranks 1, 2, 3; the other space ranks 2, 3, 4: 2 leads (ranks 2 and 1)
    calls.answer(DEFAULT_KEY, Hit(1, 0.1), Hit(2, 0.2), Hit(3, 0.3))
    calls.answer(OTHER.space_key, Hit(2, 0.4), Hit(3, 0.5), Hit(4, 0.6))
    result = await _text(fuse=[OTHER.space_key])
    assert calls.transactions == 1
    assert [i['crop_id'] for i in result['items']] == ['crop-2', 'crop-3', 'crop-1', 'crop-4']
    # an item keeps the cosine of the first space that found it
    scores = {i['crop_id']: (i['semantic_score'], i['score_space']) for i in result['items']}
    assert scores['crop-2'] == (pytest.approx(0.8), DEFAULT_KEY)
    assert scores['crop-4'] == (pytest.approx(0.4), OTHER.space_key)
    assert (result['space'], result['fuse'], result['total']) == (
        DEFAULT_KEY,
        [OTHER.space_key],
        4,
    )
    assert result['unembedded_in_scope'] == 3
    assert calls.missing_counted == [True, False]  # only the searched space's count is served


@pytest.mark.asyncio
async def test_a_fused_page_slices_the_merged_ranking(
    embedding_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedding_registry.add(OTHER)
    calls = search_fakes.install(monkeypatch)
    calls.answer(DEFAULT_KEY, Hit(1, 0.1), Hit(2, 0.2))
    calls.answer(OTHER.space_key, Hit(3, 0.1), Hit(4, 0.2))
    result = await _text(page=2, page_size=2, fuse=[OTHER.space_key])
    # both lists have two hits at ranks 1 and 2: 1 and 3 tie on rank 1 (key order), 2 and 4 on rank 2
    assert [i['crop_id'] for i in result['items']] == ['crop-2', 'crop-4']


def test_rrf_merge_scores_by_reciprocal_rank() -> None:
    first = default_space(Target.ITEM)
    x, y_first, y_other = Hit(1, 0.0), Hit(2, 0.5), Hit(2, 0.1)
    merged = semantic_search_run.rrf_merge([(first, [x, y_first]), (OTHER, [y_other])])
    # item 2 is at rank 2 and rank 1 (the larger fused score) and keeps its hit of the first list
    assert merged == [(y_first, first), (x, first)]


@pytest.mark.asyncio
async def test_a_space_this_api_cannot_encode_is_refused_not_searched(
    embedding_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = new_space(Target.ITEM, 'siglip2_b', text_model='siglip_text')
    embedding_registry.add(other)
    calls = search_fakes.install(monkeypatch)
    with pytest.raises(EmbeddingSpaceError) as excinfo:
        await _text(space_key=other.space_key)
    assert (excinfo.value.status, excinfo.value.code) == (422, 'embedding_model_unavailable')
    assert calls.spaces_searched == []
    assert calls.transactions == 0


def test_the_three_routes_document_space_and_fuse_and_the_echo() -> None:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    schema = app.openapi()
    for path in ('search/text', 'search/similar'):
        op = schema['paths'][f'/curation/projects/{{project}}/{path}']['get']
        names = {p['name'] for p in op['parameters']}
        assert {'space', 'fuse'} <= names, path
    image = schema['paths']['/curation/projects/{project}/search/image']['post']
    assert {'space', 'fuse'} <= {p['name'] for p in image['parameters']}
    response = schema['components']['schemas']['SearchTextResponse']
    assert {'space', 'fuse'} <= set(response['properties'])
    assert 'score_space' in schema['components']['schemas']['SearchItemDoc']['properties']


@pytest.mark.asyncio
async def test_box_target_fusion_searches_each_box_space(
    embedding_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_box = new_space(Target.BOX, 'mobileclip2_s2', text_model='pe_text_encoder')
    embedding_registry.add(other_box)
    calls = search_fakes.install(monkeypatch)
    primary_box = default_space(Target.BOX).space_key
    calls.answer(primary_box, Hit(1, 0.1, 'b1', False))
    calls.answer(other_box.space_key, Hit(2, 0.2, 'b3', True))
    result = await _text(target=SearchTarget.BOX, fuse=[other_box.space_key])
    assert calls.spaces_searched == [primary_box, other_box.space_key]
    assert result['fuse'] == [other_box.space_key]
    assert [(i['crop_id'], i['matched_box_id'], i['score_space']) for i in result['items']] == [
        ('crop-1', 'b1', primary_box),
        ('crop-2', 'b3', other_box.space_key),
    ]
