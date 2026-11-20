"""A true detection-only mode (#279) and the project clustering switch (#279, #292).

``embedding.mode = 'none'`` stores boxes with no vector of any kind (the whole-frame vector
included), each with its gap on the record; ``clustering.automatic = false`` keeps the background
retrains from running (ingest places nothing since lane S1a-ii).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from _content_fake import offline_file

from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.domain.embedding_state import DEFERRED
from src.services.curation.ingest_policy import (
    EmbeddingPolicy,
    IngestPolicy,
    IngestPolicyBody,
    embedding_states,
)


if TYPE_CHECKING:
    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')


def test_the_default_policy_clusters_automatically() -> None:
    assert IngestPolicyBody().clustering.automatic is True


def test_mode_none_defers_every_unlabeled_detection() -> None:
    from src.services.curation.ingest_policy import Candidate

    cands = [Candidate(0.9, 0.1, None, None), Candidate(0.2, 0.01, 'car', None, labeled=False)]
    assert embedding_states(cands, EmbeddingPolicy(mode='none')) == [DEFERRED, DEFERRED]


def _ingest(policy: IngestPolicy) -> None:
    svc, _os, _ = _make_service(detections=[(0.05, 0.05, 0.4, 0.4, 0.9, 1)])
    svc.policy = policy
    result = asyncio.run(svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg'))
    assert result.status == 'success'


def test_mode_none_stores_the_box_with_no_vector_at_all(record_rows: Record) -> None:
    _ingest(IngestPolicy(embedding=EmbeddingPolicy(mode='none')))
    assert record_rows.vectors_of('item_space') == {}
    assert record_rows.vectors_of('frame_space') == {}
    assert set(record_rows.gaps_of('item_space').values()) == {'not_selected'}
    assert set(record_rows.gaps_of('frame_space').values()) == {'not_selected'}
    assert len(record_rows.detections) == 1


def test_mode_lazy_still_embeds_the_whole_frame(record_rows: Record) -> None:
    _ingest(IngestPolicy(embedding=EmbeddingPolicy(mode='lazy')))
    assert len(record_rows.vectors_of('frame_space')) == 1
    assert record_rows.vectors_of('item_space') == {}


def test_the_policy_store_round_trips_the_clustering_switch() -> None:
    from src.services.curation.ingest_policy_store import get_ingest_policy, put_ingest_policy

    async def go() -> bool:
        await put_ingest_policy(
            IngestPolicyBody(clustering={'automatic': False}),
            expected_revision=0,
        )
        return (await get_ingest_policy()).clustering.automatic

    assert asyncio.run(go()) is False
