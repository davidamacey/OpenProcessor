"""A true detection-only project: ``embed_frame`` and ``embed_crops`` off store the boxes with no vector of any
kind, each with its gap on the record (the ``none`` switch of the retired ingest policy, now the processing choice)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from _content_fake import offline_file

from curation.ingest_fakes import _jpeg_bytes, _make_service, bound_recipe
from src.domain.embedding_state import DEFERRED
from src.services.curation.ingest_policy import EmbeddingPolicy, IngestPolicyBody, embedding_states


if TYPE_CHECKING:
    from _record_fake import Record

    from src.domain.processing_choice import ProcessingStage


pytestmark = pytest.mark.usefixtures('offline_photos')


def test_the_ingest_policy_no_longer_has_a_clustering_switch() -> None:
    assert 'clustering' not in IngestPolicyBody.model_fields
    with pytest.raises(ValueError, match='clustering'):
        IngestPolicyBody(clustering={'automatic': False})  # type: ignore[call-arg]


def test_the_embedding_modes_left_are_all_and_selected() -> None:
    for retired in ('lazy', 'none'):
        with pytest.raises(ValueError, match='mode'):
            EmbeddingPolicy(mode=retired)


def test_embed_crops_off_defers_every_unlabeled_detection() -> None:
    from src.services.curation.ingest_policy import Candidate

    cands = [Candidate(0.9, 0.1, None, None), Candidate(0.2, 0.01, 'car', None, labeled=False)]
    assert embedding_states(cands, EmbeddingPolicy(), embed_crops=False) == [DEFERRED, DEFERRED]


def _ingest(*stages_off: ProcessingStage) -> None:
    svc, _ = _make_service(detections=[(0.05, 0.05, 0.4, 0.4, 0.9, 1)])
    svc.recipe = bound_recipe(*stages_off)
    result = asyncio.run(svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg'))
    assert result.status == 'success'


def test_both_vectors_off_stores_the_box_with_no_vector_at_all(record_rows: Record) -> None:
    _ingest('embed_crops', 'embed_frame')
    assert record_rows.vectors_of('item_space') == {}
    assert record_rows.vectors_of('frame_space') == {}
    assert set(record_rows.gaps_of('item_space').values()) == {'not_selected'}
    assert set(record_rows.gaps_of('frame_space').values()) == {'not_selected'}
    assert len(record_rows.detections) == 1


def test_embed_crops_off_still_embeds_the_whole_frame(record_rows: Record) -> None:
    _ingest('embed_crops')
    assert len(record_rows.vectors_of('frame_space')) == 1
    assert record_rows.vectors_of('item_space') == {}


def test_embed_frame_off_still_embeds_the_objects(record_rows: Record) -> None:
    _ingest('embed_frame')
    assert record_rows.vectors_of('frame_space') == {}
    assert len(record_rows.vectors_of('item_space')) == 1


def test_detect_off_stores_no_object_and_no_vector(record_rows: Record) -> None:
    _ingest('detect')
    assert record_rows.detections == []
    assert record_rows.vectors_of('item_space') == {}
    assert len(record_rows.vectors_of('frame_space')) == 1
