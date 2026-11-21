"""The places a client learns that some items have no vector."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS

from src.config.region_fields import get_region_fields
from src.domain.item_filter import ItemFilter
from src.services.curation import semantic_search
from src.services.projects.combine.copy_docs import transform_item
from tests.curation import search_fakes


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
async def test_semantic_search_reports_items_it_could_not_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = search_fakes.install(monkeypatch)
    calls.unembedded = 4
    encoder = AsyncMock()
    encoder.text_model = 'pe_text_encoder'
    encoder.encode_text = lambda texts: np.zeros((len(texts), 3), dtype=np.float32)

    out = await semantic_search.semantic_text_search(
        session=search_fakes.NO_SESSION,
        pe_encoder=encoder,
        executor=None,
        query='dog',
        page=1,
        page_size=10,
    )

    assert out['unembedded_in_scope'] == 4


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
