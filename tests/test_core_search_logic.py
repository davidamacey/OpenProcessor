"""The parts of the core searches that need no database: class mapping, the text query, the
refusals made before a session opens, and the object search's category routing."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.core_reads import PhotoRow
from src.domain.object_classes import (
    DetectionCategory,
    category_of_index,
    category_of_name,
    index_of_name,
    names_of_category,
    names_of_indexes,
)
from src.domain.wire_ids import public_image_id
from src.services import core_search


def _photo(identifier: str | None, meta: Any = None) -> PhotoRow:
    return PhotoRow(1, uuid.UUID(int=7), identifier, meta, 10, 10, 5, None, b'x' * 16, 'k')


def test_a_class_name_gives_its_index_and_category() -> None:
    assert [index_of_name(n) for n in ('person', 'car', 'truck')] == [0, 2, 7]
    assert category_of_name('motorcycle') is DetectionCategory.VEHICLE
    assert category_of_name('person') is DetectionCategory.PERSON
    assert category_of_name('chair') is DetectionCategory.OTHER
    assert category_of_name(None) is DetectionCategory.OTHER
    assert category_of_index(56) is DetectionCategory.OTHER


def test_a_category_names_its_classes_and_an_unknown_index_names_nothing() -> None:
    assert names_of_category(DetectionCategory.VEHICLE) == [
        'car',
        'motorcycle',
        'bus',
        'truck',
        'boat',
    ]
    assert names_of_category(DetectionCategory.PERSON) == ['person']
    assert names_of_indexes([2, 56, 0]) == ['car', 'person']


def test_the_client_identifier_is_the_wire_id_else_the_content_id() -> None:
    assert public_image_id('client-7', uuid.UUID(int=7)) == 'client-7'
    assert public_image_id(None, uuid.UUID(int=7)) == uuid.UUID(int=7).hex
    assert core_search.image_path_of(_photo('c', {'image_path': '/a/b.jpg'})) == '/a/b.jpg'
    assert core_search.image_path_of(_photo('c', {'other': 1})) == 'c'
    assert core_search.image_path_of(_photo(None, 'not a dict')) == uuid.UUID(int=7).hex


def test_a_text_query_matches_words_as_prefixes_or_as_a_phrase() -> None:
    assert core_search.ocr_query('STOP sign!', exact=False) == 'STOP:* | sign:*'
    assert core_search.ocr_query('STOP sign!', exact=True) == 'STOP sign'
    assert core_search.ocr_query("a'b | c:*", exact=False) == 'a:* | b:* | c:*'
    assert core_search.ocr_query('!!! ...', exact=False) is None


@pytest.mark.asyncio
async def test_a_page_deeper_than_the_bound_is_refused_before_any_read() -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await core_search.search_by_ocr(None, 'stop', 100, 0.0, 101, fuzzy=True)  # type: ignore[arg-type]
    assert refused.value.status_code == 400


@pytest.mark.asyncio
async def test_a_text_with_no_word_finds_nothing_without_a_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(core_search, 'current_project_id', lambda: uuid.UUID(int=1))
    answer = await core_search.search_by_ocr(None, '...', 10, 0.0, 0, fuzzy=True)  # type: ignore[arg-type]
    assert answer.results == []
    assert answer.total_results == 0


def _detections(class_id: int, count: int = 1) -> Any:
    async def detect(_bytes: bytes) -> dict[str, Any]:
        return {
            'num_dets': count,
            'classes': [class_id] * count,
            'scores': [0.9] * count,
            'normalized_boxes': [np.array([0.1, 0.1, 0.5, 0.5])] * count,
            'box_embeddings': [np.zeros(4, dtype=np.float32)] * count,
        }

    return detect


@pytest.mark.asyncio
async def test_an_object_of_a_class_with_no_object_search_is_422(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(core_search, '_detect_objects', _detections(56))
    with pytest.raises(RequestRejectedError) as refused:
        await core_search.search_by_object(None, b'x', 0, 10, 0.5, None)  # type: ignore[arg-type]
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'object_class_not_indexed'


@pytest.mark.asyncio
async def test_no_object_or_a_box_out_of_range_is_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core_search, '_detect_objects', _detections(2, count=0))
    with pytest.raises(RequestRejectedError, match='No objects detected'):
        await core_search.search_by_object(None, b'x', 0, 10, 0.5, None)  # type: ignore[arg-type]
    monkeypatch.setattr(core_search, '_detect_objects', _detections(2, count=2))
    with pytest.raises(RequestRejectedError, match=r'out of range \(0-1\)'):
        await core_search.search_by_object(None, b'x', 5, 10, 0.5, None)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_no_face_in_the_query_photo_is_400(monkeypatch: pytest.MonkeyPatch) -> None:
    async def none_found(_bytes: bytes, _confidence: float) -> dict[str, Any]:
        return {'num_faces': 0, 'faces': [], 'embeddings': []}

    monkeypatch.setattr(core_search.engine_inference, 'detect_faces', none_found)
    with pytest.raises(RequestRejectedError, match='No faces detected'):
        await core_search.search_by_face(None, b'x', 0, 10, 0.7)  # type: ignore[arg-type]
