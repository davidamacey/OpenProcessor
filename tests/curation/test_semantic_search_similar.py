"""``semantic_similar_search``: the query is the stored vector of a crop or of one of its boxes.

The database reads are stood in for by ``search_fakes``; ``tests/db/test_vector_search.py`` proves
the SQL (including the box join and the stale flag).
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _embedding_registry_fake import default_space

from src.core.exceptions import RequestRejectedError
from src.db.repos.vector_search import Hit, Subject
from src.domain.embedding_spaces import Target
from src.schemas.curation.search_target import SearchTarget
from src.services.curation import semantic_search
from tests.curation import search_fakes


ITEM = default_space(Target.ITEM)
BOX = default_space(Target.BOX)
CROP = '11111111111141118111111111111111'
ITEM_KEY, BOX_KEY = 11, 99


async def _similar(**kwargs: Any) -> dict[str, Any]:
    args: dict[str, Any] = {'session': object(), 'crop_id': CROP, 'page': 1, 'page_size': 10}
    return await semantic_search.semantic_similar_search(**{**args, **kwargs})


def _calls(monkeypatch: pytest.MonkeyPatch, *, box: bool = False) -> search_fakes.SearchCalls:
    calls = search_fakes.install(monkeypatch)
    calls.subject = Subject(ITEM_KEY, BOX_KEY if box else None, 'abcdefabcdef', 5)
    return calls


async def _refused(**kwargs: Any) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as raised:
        await _similar(**kwargs)
    return raised.value


@pytest.mark.asyncio
async def test_similar_uses_the_stored_vector_as_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[0.5,0.5,0.0,0.0]'
    calls.answer(ITEM.space_key, Hit(7, 0.2))
    result = await _similar()
    assert calls.vectors == ['[0.5,0.5,0.0,0.0]']
    assert [i['crop_id'] for i in result['items']] == ['crop-7']
    assert calls.asked_subject == [(uuid.UUID(CROP), None)]


@pytest.mark.asyncio
async def test_similar_serves_the_source_thumbnail_with_the_content_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[1.0]'
    monkeypatch.setattr(semantic_search, 'project_api_base', lambda: '/p')
    result = await _similar()
    assert result['source_thumbnail_url'] == f'/p/crops/{CROP}/thumbnail?v=5&c=abcdefabcdef'


@pytest.mark.asyncio
async def test_similar_excludes_self_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[1.0]'
    await _similar()
    assert calls.wheres[0].params['search_self'] == ITEM_KEY


@pytest.mark.asyncio
async def test_similar_keeps_self_when_exclude_self_false(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[1.0]'
    await _similar(exclude_self=False)
    assert 'search_self' not in calls.wheres[0].params
    assert calls.excluded == [None]


@pytest.mark.asyncio
async def test_similar_applies_the_text_search_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[1.0]'
    await _similar(date_to='2024-03-01', include_test=True)
    (where,) = calls.wheres
    assert where.params['search_to'] == '2024-03-01'
    assert 'NOT s.holdout' not in where.where


@pytest.mark.asyncio
async def test_similar_unknown_crop_is_404_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch)
    calls.subject = None
    refused = await _refused()
    assert refused.status_code == 404
    assert refused.detail['error'] == 'not_found'


@pytest.mark.asyncio
async def test_similar_a_crop_id_that_is_no_id_is_404_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _calls(monkeypatch)
    refused = await _refused(crop_id='not-a-crop')
    assert refused.status_code == 404
    assert calls.asked_subject == []


@pytest.mark.asyncio
async def test_similar_crop_without_vector_is_409(monkeypatch: pytest.MonkeyPatch) -> None:
    _calls(monkeypatch)
    refused = await _refused()
    assert refused.status_code == 409
    assert refused.detail['error'] == 'crop_not_embedded'


@pytest.mark.asyncio
async def test_similar_reports_unembedded_in_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[1.0]'
    calls.unembedded = 12
    assert (await _similar())['unembedded_in_scope'] == 12


@pytest.mark.asyncio
async def test_similar_unknown_box_is_404_box_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _calls(monkeypatch)  # the crop exists, the box does not
    refused = await _refused(box_id='b9')
    assert refused.status_code == 404
    assert refused.detail['error'] == 'box_not_found'


@pytest.mark.asyncio
async def test_similar_box_without_vector_is_409_box_not_embedded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _calls(monkeypatch, box=True)
    refused = await _refused(box_id='b1')
    assert refused.status_code == 409
    assert refused.detail['error'] == 'box_not_embedded'


@pytest.mark.asyncio
async def test_similar_box_id_uses_the_stored_box_vector_as_the_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _calls(monkeypatch, box=True)
    calls.stored[BOX_KEY] = '[0.0,1.0,0.0,0.0]'
    calls.stored[ITEM_KEY] = '[9.0]'
    await _similar(box_id='b1', target=SearchTarget.BOX)
    assert calls.vectors == ['[0.0,1.0,0.0,0.0]']
    assert calls.asked_subject == [(uuid.UUID(CROP), 'b1')]


@pytest.mark.asyncio
async def test_similar_box_id_with_item_target_searches_items_by_the_box_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _calls(monkeypatch, box=True)
    calls.stored[BOX_KEY] = '[0.0,1.0,0.0,0.0]'
    calls.answer(ITEM.space_key, Hit(7, 0.2))
    result = await _similar(box_id='b1', target=SearchTarget.ITEM)
    assert calls.spaces_searched == [ITEM.space_key]
    assert 'matched_box_id' not in result['items'][0]
    assert calls.wheres[0].params['search_self'] == ITEM_KEY  # the source crop is dropped whole


@pytest.mark.asyncio
async def test_exclude_self_with_a_box_drops_that_box_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch, box=True)
    calls.stored[BOX_KEY] = '[1.0]'
    await _similar(box_id='b1', target=SearchTarget.BOX)
    assert calls.excluded == [BOX_KEY]
    assert 'search_self' not in calls.wheres[0].params


@pytest.mark.asyncio
async def test_box_target_without_box_id_excludes_the_source_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[1.0]'
    await _similar(target=SearchTarget.BOX)
    assert calls.spaces_searched == [BOX.space_key]
    assert calls.excluded == [None]
    assert calls.wheres[0].params['search_self'] == ITEM_KEY


@pytest.mark.asyncio
async def test_a_box_search_names_the_matched_box_and_whether_it_is_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[1.0]'
    calls.answer(BOX.space_key, Hit(7, 0.1, 'b2', True), Hit(5, 0.2, 'b1', False))
    result = await _similar(target=SearchTarget.BOX)
    assert [(i['matched_box_id'], i['matched_box_stale']) for i in result['items']] == [
        ('b2', True),
        ('b1', False),
    ]


@pytest.mark.asyncio
async def test_similar_runs_in_one_transaction(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch)
    calls.stored[ITEM_KEY] = '[1.0]'
    await _similar()
    assert calls.transactions == 1
