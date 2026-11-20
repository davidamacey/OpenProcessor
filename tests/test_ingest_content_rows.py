"""Core ingest stores each image's content row whatever ``skip_duplicates`` says (ruling 13).

With the flag off: new bytes get their row; a byte copy of another image is stored and indexed
anyway and gets no row of its own (the holder's row stands for those bytes, so core grouping sees
the content once); an image id that already holds other bytes is still refused. Only the refusal
of a duplicate depends on the flag.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.domain.content_ref import ContentRef
from src.services.visual_search import VisualSearchService
from tests import (
    test_ingest_batch_characterization as batch,
    test_ingest_single_characterization as single,
)
from tests._engine_fake import install_scripted


def _service(opensearch: object) -> VisualSearchService:
    svc = VisualSearchService.__new__(VisualSearchService)
    svc.opensearch = opensearch  # type: ignore[assignment]
    svc.inference = None  # type: ignore[assignment]
    return svc


def _rows(content_rows: Any) -> list[tuple[str, str]]:
    return sorted((v[0], v[1]) for v in content_rows.core_rows.values())


async def _single(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], list[str]]:
    install_scripted(
        monkeypatch,
        {single.DATA: {'yolo': single.YOLO, 'face': single._faces(0), 'ocr': {'num_texts': 0}}},
    )
    opensearch = single.FakeOpenSearch({})
    result = await _service(opensearch).ingest_image(single.DATA, 'id-1', skip_duplicates=False)
    return result, [kw['image_id'] for name, kw in opensearch.calls if name == 'ingest_image']


@pytest.mark.asyncio
async def test_single_new_bytes_store_their_row_with_the_flag_off(
    monkeypatch: pytest.MonkeyPatch, content_rows: Any
) -> None:
    result, indexed = await _single(monkeypatch)
    assert result['status'] == 'success'
    assert indexed == ['id-1']
    assert _rows(content_rows) == [('id-1', 'id-1')]


@pytest.mark.asyncio
async def test_single_copy_is_indexed_without_a_row_of_its_own(
    monkeypatch: pytest.MonkeyPatch, content_rows: Any
) -> None:
    content_rows.core_rows[single._hash(single.DATA)] = (
        'old-1',
        '/old.jpg',
        ContentRef.of_bytes(single.DATA),
    )
    result, indexed = await _single(monkeypatch)
    assert result['status'] == 'success'
    assert indexed == ['id-1']
    assert _rows(content_rows) == [('old-1', '/old.jpg')]


@pytest.mark.asyncio
async def test_single_id_holding_other_bytes_is_refused_with_the_flag_off(
    monkeypatch: pytest.MonkeyPatch, content_rows: Any
) -> None:
    content_rows.core_rows['taken'] = ('id-1', '/taken', ContentRef.of_bytes(b'other bytes'))
    result, indexed = await _single(monkeypatch)
    assert result == {
        'status': 'error',
        'image_id': 'id-1',
        'error': 'image id-1 already holds other content',
    }
    assert indexed == []


async def _batch(
    monkeypatch: pytest.MonkeyPatch, images: list[tuple[bytes, str, str | None]]
) -> tuple[dict[str, Any], list[str]]:
    install_scripted(monkeypatch, {batch.IMG[k]: v for k, v in batch.BASE_SCRIPT.items()})
    opensearch = batch.FakeOpenSearch({})
    result = await _service(opensearch).ingest_batch(images, skip_duplicates=False)
    indexed = [
        d['image_id']
        for name, call in opensearch.calls
        if name == 'bulk_ingest'
        for d in call['documents']
    ]
    return result, indexed


@pytest.mark.asyncio
async def test_batch_new_bytes_store_their_rows_with_the_flag_off(
    monkeypatch: pytest.MonkeyPatch, content_rows: Any
) -> None:
    result, indexed = await _batch(monkeypatch, batch.IMAGES)
    assert result['processed'] == 4
    assert result['duplicates'] == 0
    assert sorted(indexed) == ['id-a', 'id-b', 'id-c', 'id-d']
    assert _rows(content_rows) == [
        ('id-a', 'id-a'),
        ('id-b', '/p/b.jpg'),
        ('id-c', '/p/c.jpg'),
        ('id-d', '/p/d.jpg'),
    ]


@pytest.mark.asyncio
async def test_batch_copies_are_indexed_without_rows_of_their_own(
    monkeypatch: pytest.MonkeyPatch, content_rows: Any
) -> None:
    """A copy of a stored image and a copy of an earlier image of the same batch."""
    content_rows.core_rows[batch._hash(batch.IMG['b'])] = (
        'old-b',
        '/old/b.jpg',
        ContentRef.of_bytes(batch.IMG['b']),
    )
    images = [
        (batch.IMG['a'], 'id-a', None),
        (batch.IMG['a'], 'id-a2', None),
        (batch.IMG['b'], 'id-b', '/p/b.jpg'),
    ]
    result, indexed = await _batch(monkeypatch, images)
    assert result['duplicates'] == 0
    assert sorted(indexed) == ['id-a', 'id-a2', 'id-b']
    assert _rows(content_rows) == [('id-a', 'id-a'), ('old-b', '/old/b.jpg')]


@pytest.mark.asyncio
async def test_batch_id_holding_other_bytes_is_refused_with_the_flag_off(
    monkeypatch: pytest.MonkeyPatch, content_rows: Any
) -> None:
    content_rows.core_rows['taken-id-c'] = ('id-c', '/taken', ContentRef.of_bytes(b'other'))
    result, indexed = await _batch(monkeypatch, batch.IMAGES)
    assert sorted(indexed) == ['id-a', 'id-b', 'id-d']
    assert result['error_details'] == [
        {'image_id': 'id-c', 'error': 'image id-c already holds other content'}
    ]
