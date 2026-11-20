"""The places a client learns that some items have no vector."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS
from _msearch_fake import install_msearch

from src.config.region_fields import get_region_fields
from src.domain.item_filter import ItemFilter
from src.services.curation import semantic_search
from src.services.curation.crop_orders import ordered_crops_page
from src.services.projects.combine.copy_docs import transform_item


def _terms_fields(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        if isinstance(node.get('terms'), dict) and 'field' in node['terms']:
            found.append(node['terms']['field'])
        for v in node.values():
            found += _terms_fields(v)
    return found


def test_item_filter_state_uses_the_shared_state_clause() -> None:
    from src.domain.embedding_state import state_clause
    from src.services.curation.item_filter import item_filter_clauses

    out = item_filter_clauses(
        ItemFilter(embedding_state=['failed']), embedding=DEFAULT_WRITE_FIELDS
    )
    assert out == [state_clause('failed', 'embedding_state')]


@pytest.mark.asyncio
async def test_semantic_search_reports_items_it_could_not_search() -> None:
    os_fake = install_msearch(AsyncMock())
    os_fake.search = AsyncMock(return_value={'hits': {'total': {'value': 0}, 'hits': []}})
    os_fake.count = AsyncMock(return_value={'count': 4})
    encoder = AsyncMock()
    encoder.text_model = 'pe_text_encoder'
    encoder.encode_text = lambda texts: np.zeros((len(texts), 3), dtype=np.float32)

    out = await semantic_search.semantic_text_search(
        opensearch=os_fake,
        pe_encoder=encoder,
        executor=None,
        query='dog',
        page=1,
        page_size=10,
    )

    assert out['unembedded_in_scope'] == 4
    body = os_fake.count.call_args.kwargs['body']['query']['bool']['filter']
    assert {'bool': {'must_not': [{'exists': {'field': 'pe_embedding'}}]}} in body


@pytest.mark.asyncio
async def test_ordered_page_reports_how_many_it_could_not_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _diverse(*_: Any, **__: Any) -> list[str]:
        return ['a', 'b']

    monkeypatch.setattr('src.services.curation.diverse_order.compute_diverse_order', _diverse)
    os_fake = AsyncMock()
    os_fake.count = AsyncMock(return_value={'count': 7})

    async def _fetch(_: Any, ids: list[str]) -> list[dict[str, Any]]:
        return [{'crop_id': i} for i in ids]

    page = await ordered_crops_page(
        os_fake,
        index='items',
        order='diverse',
        query_clause={'match_all': {}},
        cluster_uid=None,
        item_filter=ItemFilter(),
        cursor=None,
        limit=10,
        k=None,
        n_pool=10,
        fetch_items=_fetch,
    )
    assert page is not None
    assert (page['n_pool'], page['n_unembedded']) == (10, 3)
    # The ordering cannot rank them and never embeds: it hands back the request that would.
    request = page['suggested_reprocess']
    assert request['scopes'] == ['embed']
    assert request['dry_run'] is True
    assert request['targets']['filter']['embedding_state'] == ['not_selected', 'deferred', 'failed']


def _space_copy(target_dim: int):
    from projects.combine.world import legacy_space

    from src.domain.embedding_spaces import Target
    from src.services.projects.combine.spaces import SpaceCopy, SpacePair

    def pair(target: Target) -> SpacePair:
        return SpacePair(legacy_space(target), legacy_space(target, dim=target_dim))

    return SpaceCopy(pair(Target.ITEM), pair(Target.FRAME), pair(Target.BOX))


def test_combine_marks_a_dropped_vector_deferred() -> None:
    item = {
        'crop_id': 'c',
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        'pe_embedding': [0.1, 0.2],
        'embedding_state': 'embedded',
    }
    doc, dropped = transform_item(
        item,
        target_image_id='i',
        target_image_path_='/p',
        target_class=None,
        job_id='j',
        origin_project='o',
        now='n',
        spaces=_space_copy(3),
        fields=get_region_fields(),
    )
    assert dropped is True
    assert 'pe_embedding' not in doc
    assert doc['embedding_state'] == 'deferred'

    kept, dropped = transform_item(
        item,
        target_image_id='i',
        target_image_path_='/p',
        target_class=None,
        job_id='j',
        origin_project='o',
        now='n',
        spaces=_space_copy(2),
        fields=get_region_fields(),
    )
    assert dropped is False
    assert kept['embedding_state'] == 'embedded'


@pytest.mark.asyncio
async def test_pipeline_snapshot_counts_items_waiting_for_a_vector() -> None:
    from src.services.curation.autolabel.health_snapshot import pipeline_health_snapshot

    os_fake = AsyncMock()
    os_fake.search = AsyncMock(
        return_value={
            'hits': {'total': {'value': 9}},
            'aggregations': {'unembedded': {'doc_count': 4}},
        }
    )
    snap = await pipeline_health_snapshot(os_fake)
    assert snap['unembedded'] == 4
    aggs = os_fake.search.call_args.kwargs['body']['aggs']
    assert aggs['unembedded']['filter'] == {
        'bool': {'must_not': [{'exists': {'field': 'pe_embedding'}}]}
    }
