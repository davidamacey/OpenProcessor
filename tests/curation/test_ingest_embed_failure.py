"""An embedding failure at ingest is marked on the item and counted, never silent."""

from __future__ import annotations

from typing import Any

import pytest
from _content_fake import offline_file, offline_files
from tritonclient.utils import InferenceServerException

from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.routers.curation._common_models import batch_response
from src.services.curation.ingest_gpu_decode import GpuDecodeFrame


pytestmark = pytest.mark.usefixtures('offline_photos')


@pytest.fixture
def failing_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine answered the detection but its crop vectors cannot be read (an encoder that
    raised): the embed step marks the items failed."""

    def crop_embedding(_self: Any, _item: Any) -> Any:
        raise InferenceServerException('triton down')

    monkeypatch.setattr(GpuDecodeFrame, 'crop_embedding', crop_embedding)


@pytest.mark.asyncio
async def test_encoder_failure_marks_items_failed_and_counts_them(
    failing_encoder: None, record_rows: Any
) -> None:
    svc, _os, _ = _make_service()
    result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')

    assert result.status == 'success'
    assert (result.n_crops, result.n_embedded, result.n_not_embedded) == (1, 0, 1)
    assert result.n_embed_failed == 1
    [item_key] = [key for key, _photo in record_rows.items.values()]
    assert record_rows.gaps_of('item_space') == {item_key: 'failed'}
    assert record_rows.vectors_of('item_space') == {}


@pytest.mark.asyncio
async def test_success_marks_items_embedded(record_rows: Any) -> None:
    svc, _os, _ = _make_service()
    result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')

    assert (result.n_embedded, result.n_not_embedded, result.n_embed_failed) == (1, 0, 0)
    [item_key] = [key for key, _photo in record_rows.items.values()]
    assert list(record_rows.vectors_of('item_space')) == [item_key]
    assert record_rows.gaps_of('item_space') == {}


@pytest.mark.asyncio
async def test_batch_summary_and_wire_sum_the_counters(failing_encoder: None) -> None:
    svc, _, _ = _make_service()
    batch = await svc.ingest_batch(
        offline_files([_jpeg_bytes(seed=1), _jpeg_bytes(seed=2)]), ['/tmp/a.jpg', '/tmp/b.jpg']
    )

    assert (batch.summary.n_embedded, batch.summary.n_not_embedded) == (0, 2)
    assert batch.summary.n_embed_failed == 2
    wire: Any = batch_response(batch, [])
    assert (wire.summary.n_embedded, wire.summary.n_not_embedded) == (0, 2)
    assert [r.n_not_embedded for r in wire.results] == [1, 1]
    assert wire.summary.n_embed_failed == 2
    assert [r.n_embed_failed for r in wire.results] == [1, 1]
