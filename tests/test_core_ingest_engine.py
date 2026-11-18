"""Core ``/ingest`` on the frame engine: one engine call per image with the plan of the ingest
route, a file read by its key, the encoder's width, and an engine that is busy or answers the
wrong width (nothing is stored)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.config.settings import TritonModelConfig
from src.core.exceptions import EngineUnavailableError, RequestRejectedError
from src.domain import frame_engine_wire as wire
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.visual_search import VisualSearchService
from tests._engine_fake import FakeEngine, detect_outputs, install, ocr_outputs, unit


FILE = PhotoFile('source/source_root/a.jpg', ContentRef(size=12, imohash='a' * 32, sha256='b' * 64))


class _Index:
    """The index the ingest writes to: records what it is asked to store."""

    def __init__(self) -> None:
        self.stored: list[dict[str, Any]] = []
        self.bulk: list[list[dict[str, Any]]] = []
        self.client = self

    async def ingest_image(self, **kw: Any) -> dict[str, Any]:
        self.stored.append(kw)
        return {'global': True, 'vehicles': 0, 'people': 0, 'skipped': 0, 'errors': []}

    async def mget(self, index: str, body: dict[str, Any], _source: bool = False) -> Any:
        return {'docs': [{'_id': i, 'found': True} for i in body['ids']]}

    async def bulk_ingest(self, documents: list[dict[str, Any]], refresh: bool = False) -> Any:
        self.bulk.append(documents)
        return {'global': len(documents)}


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    return install(monkeypatch)


def _service(index: _Index) -> VisualSearchService:
    service = VisualSearchService.__new__(VisualSearchService)
    service.opensearch = index  # type: ignore[assignment]
    service.inference = None  # type: ignore[assignment]
    return service


FLAGS: dict[str, Any] = {
    'skip_duplicates': False,
    'detect_near_duplicates': False,
    'enable_ocr': False,
    'enable_detection': False,
    'enable_faces': False,
}


@pytest.mark.asyncio
async def test_a_file_image_is_a_source_input_not_bytes(engine: FakeEngine) -> None:
    engine.outputs = {wire.WHOLE_EMBEDDING: unit(1024)}
    index = _Index()
    result = await _service(index).ingest_batch([(FILE, 'id-a', None)], **FLAGS)

    assert result['processed'] == 1
    ((photo, plan, _),) = engine.calls
    assert photo == FILE
    assert plan.branches == ('embed_frame',)
    assert index.bulk[0][0]['imohash'] == 'a' * 32
    assert index.bulk[0][0]['file_size_bytes'] == 12


@pytest.mark.asyncio
async def test_one_engine_call_gives_detections_with_their_crop_vectors(
    engine: FakeEngine,
) -> None:
    engine.outputs = {
        **detect_outputs([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]], [0.9, 0.8], [2, 0]),
        wire.CROP_EMBEDDINGS: unit(1024, 2),
        wire.CROP_EMBEDDED: np.ones(2, np.bool_),
        wire.WHOLE_EMBEDDING: unit(1024),
    }
    index = _Index()
    await _service(index).ingest_image(b'bytes', 'id-1', **{**FLAGS, 'enable_detection': True})

    ((photo, plan, _),) = engine.calls
    assert photo == b'bytes'
    assert plan.branches == ('detect', 'embed_frame', 'embed_crops')
    (stored,) = index.stored
    assert stored['box_embeddings'].shape == (2, 1024)
    assert stored['det_classes'] == [2, 0]
    assert (stored['image_width'], stored['image_height']) == (200, 100)


@pytest.mark.asyncio
async def test_the_zero_vector_of_a_run_without_the_frame_encoder_is_core_width(
    engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    engine.outputs = ocr_outputs([])
    index = _Index()
    await _service(index).ingest_image(
        b'bytes', 'id-1', **{**FLAGS, 'enable_clip': False, 'enable_ocr': True}
    )
    assert index.stored[0]['global_embedding'].shape == (512,)


@pytest.mark.asyncio
async def test_a_busy_engine_is_raised_for_the_503_and_nothing_is_stored(
    engine: FakeEngine,
) -> None:
    engine.status = 'gpu_memory'
    index = _Index()
    with pytest.raises(EngineUnavailableError):
        await _service(index).ingest_image(b'bytes', 'id-1', **FLAGS)
    with pytest.raises(EngineUnavailableError):
        await _service(index).ingest_batch([(b'bytes', 'id-1', None)], **FLAGS)
    assert not index.stored
    assert not index.bulk


@pytest.mark.asyncio
async def test_a_photo_the_engine_cannot_decode_is_that_images_error(
    engine: FakeEngine,
) -> None:
    engine.status = 'corrupt'
    index = _Index()
    batch = await _service(index).ingest_batch([(b'bytes', 'id-1', None)], **FLAGS)
    single = await _service(index).ingest_image(b'bytes', 'id-2', **FLAGS)

    assert batch['error_details'][0]['image_id'] == 'id-1'
    assert single['status'] == 'error'
    assert not index.stored
    assert not index.bulk


@pytest.mark.asyncio
async def test_a_vector_of_another_width_is_the_502_and_nothing_is_stored(
    engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    engine.outputs = {wire.WHOLE_EMBEDDING: unit(1024)}
    index = _Index()
    with pytest.raises(RequestRejectedError) as single:
        await _service(index).ingest_image(b'bytes', 'id-1', **FLAGS)
    with pytest.raises(RequestRejectedError):
        await _service(index).ingest_batch([(b'bytes', 'id-1', None)], **FLAGS)

    assert single.value.status_code == 502
    assert single.value.detail['code'] == 'encoder_width_mismatch'
    assert not index.stored
    assert not index.bulk


@pytest.mark.asyncio
async def test_a_stored_duplicate_of_a_file_is_found_with_no_bytes_in_hand(
    engine: FakeEngine, content_rows: Any, photo_front: Any
) -> None:
    photo = photo_front.file('a.jpg', b'one photo')
    content_rows.core_rows[photo.content.imohash] = ('old-1', '/old.jpg', photo.content)
    index = _Index()
    result = await _service(index).ingest_batch(
        [(photo, 'id-a', None)], **{**FLAGS, 'skip_duplicates': True}
    )

    assert (result['processed'], result['duplicates']) == (0, 1)
    assert result['duplicate_details'][0]['existing_image_id'] == 'old-1'
    assert not engine.calls
    assert not index.bulk


@pytest.mark.asyncio
async def test_a_duplicate_within_one_batch_of_files_is_found_by_the_claim(
    engine: FakeEngine, content_rows: Any, photo_front: Any
) -> None:
    engine.outputs = {wire.WHOLE_EMBEDDING: unit(1024)}
    first = photo_front.file('a.jpg', b'same photo')
    copy = photo_front.file('sub/b.jpg', b'same photo')
    other = photo_front.file('c.jpg', b'another photo')
    index = _Index()
    result = await _service(index).ingest_batch(
        [(first, 'id-a', '/a.jpg'), (copy, 'id-b', '/sub/b.jpg'), (other, 'id-c', '/c.jpg')],
        **{**FLAGS, 'skip_duplicates': True},
    )

    assert (result['processed'], result['duplicates']) == (2, 1)
    assert [photo for photo, _, _ in engine.calls] == [first, copy, other]
    assert sorted(v[0] for v in content_rows.core_rows.values()) == ['id-a', 'id-c']
    assert {d['image_id'] for d in index.bulk[0]} == {'id-a', 'id-c'}
    assert result['duplicate_details'][0]['image_id'] == 'id-b'


@pytest.mark.asyncio
async def test_a_single_file_is_claimed_from_its_content_reference(
    engine: FakeEngine, content_rows: Any, photo_front: Any
) -> None:
    engine.outputs = {wire.WHOLE_EMBEDDING: unit(1024)}
    photo = photo_front.file('a.jpg', b'one photo')
    index = _Index()
    result = await _service(index).ingest_image(
        photo, 'id-a', '/a.jpg', **{**FLAGS, 'skip_duplicates': True}
    )

    assert result['status'] == 'success'
    assert content_rows.core_rows[photo.content.imohash] == ('id-a', '/a.jpg', photo.content)
