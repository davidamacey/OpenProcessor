"""Core ingest with ``skip_duplicates=False`` against the real ``image_contents`` table (ruling 13):
both byte-equal images are stored and indexed, and the content has one row, the holder's."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.repos import image_contents as repo
from src.db.session import async_session_factory, core_tx
from src.domain.content_ref import ContentRef
from src.services.visual_search import VisualSearchService
from tests import (
    test_ingest_batch_characterization as batch,
    test_ingest_single_characterization as single,
)
from tests._engine_fake import install_scripted


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


def _bytes() -> bytes:
    return f'core-ingest-{uuid.uuid4().hex}'.encode()


async def _holders(data: bytes) -> list[str]:
    async with async_session_factory()() as session, core_tx(session, 'test'):
        rows = await repo.rows_for_imohash(session, None, ContentRef.of_bytes(data).imohash)
    return sorted(row.image_id for row in rows)


def _service(opensearch: object) -> VisualSearchService:
    svc = VisualSearchService.__new__(VisualSearchService)
    svc.opensearch = opensearch  # type: ignore[assignment]
    svc.inference = None  # type: ignore[assignment]
    return svc


async def test_batch_copy_is_stored_and_the_content_keeps_one_row(
    pg_registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _bytes()
    install_scripted(monkeypatch, {data: batch.BASE_SCRIPT['a']})
    opensearch = batch.FakeOpenSearch({})
    result = await _service(opensearch).ingest_batch(
        [(data, 'core-first', None), (data, 'core-copy', None)],
        skip_duplicates=False,
        detect_near_duplicates=False,
    )

    indexed = sorted(
        d['image_id']
        for name, call in opensearch.calls
        if name == 'bulk_ingest'
        for d in call['documents']
    )
    assert (result['processed'], result['duplicates']) == (2, 0)
    assert indexed == ['core-copy', 'core-first']
    assert await _holders(data) == ['core-first']


async def test_single_copy_is_stored_and_the_content_keeps_one_row(
    pg_registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _bytes()
    script = {'yolo': single.YOLO, 'face': single._faces(0), 'ocr': {'num_texts': 0}}
    install_scripted(monkeypatch, {data: script})
    opensearch = single.FakeOpenSearch({})
    svc = _service(opensearch)
    first = await svc.ingest_image(data, 'core-one', skip_duplicates=False)
    copy = await svc.ingest_image(data, 'core-two', skip_duplicates=False)

    indexed = [kw['image_id'] for name, kw in opensearch.calls if name == 'ingest_image']
    assert (first['status'], copy['status']) == ('success', 'success')
    assert indexed == ['core-one', 'core-two']
    assert await _holders(data) == ['core-one']
