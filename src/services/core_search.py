"""The ``/search/*`` routes of the inference API, answered from the ``core`` library.

Each search is one filtered vector search over a space of ``core`` (:func:`search_space`) or, for
text in a picture, the library's word search (``ix_photo_search_doc``). The query vector is made
before the database session opens (the engine or the text encoder), so no session is held across
a model (LANE_RULES 3.10). A hit is a pure cosine: ``min_score`` cuts it and no search floor
applies, so the wire is the one the global index served. A photo in the trash or hidden is never
a hit. Hits are turned into wire answers from set reads (:mod:`src.db.repos.core_reads`).
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.registry import FilterSql
from src.db.repos import core_reads as reads
from src.db.repos.vectors import vector_literal
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.object_classes import (
    DetectionCategory,
    category_of_index,
    category_of_name,
    index_of_name,
    names_of_category,
    names_of_indexes,
)
from src.domain.person_identity import shown_confidence
from src.domain.wire_ids import public_image_id, to_wire
from src.schemas.search import (
    FaceSearchResponse,
    FaceSearchResult,
    ObjectSearchResponse,
    ObjectSearchResult,
    OCRSearchResponse,
    OCRSearchResult,
    SearchResponse,
    SearchResult,
)
from src.services import core_encoder, engine_inference
from src.services.curation.identity_text_mode import identity_text_searchable
from src.services.embedding_spaces.resolve import embedding_space
from src.services.inference import InferenceService
from src.services.library.exclusion_filters import ViewFilter, view_filter
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Sequence

    import numpy as np
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.vector_search import Hit

#: ``page * top_k`` of an OCR search stops here; a deeper page is a 400 (a keyset walk of the
#: ranked photos is bounded, never an ``OFFSET``).
OCR_MAX_DEPTH = 10_000
_PHOTO_VISIBLE_HERE = 's.trashed_at IS NULL AND NOT s.hidden'
_WORD = re.compile(r'\w+')
_PHOTO_VISIBLE = (
    'EXISTS (SELECT 1 FROM photo_state ps WHERE ps.photo_key = s.photo_key '
    'AND ps.trashed_at IS NULL AND NOT ps.hidden)'
)


def frame_filter(view: ViewFilter) -> FilterSql:
    """The photos a frame search may answer: not in the trash, not hidden, and kept by the library's
    exclusion rules (the frame space's rows are ``photo_state s``)."""
    return FilterSql(' AND '.join([_PHOTO_VISIBLE_HERE, *view.where]), view.params)


def face_filter(view: ViewFilter) -> FilterSql:
    """The faces a face search may answer: those on a photo that is not hidden (a locked photo is hidden
    too: ``ps`` is the face's ``photo_state``) and that the exclusion rules keep (the face space's photo is
    ``fc.photo_key``)."""
    return FilterSql(' AND '.join(['NOT ps.hidden', *view.on('fc.photo_key')]), view.params)


def _metadata(photo: reads.PhotoRow) -> dict[str, Any] | None:
    meta = photo.client_metadata
    return meta if isinstance(meta, dict) else None


def image_path_of(photo: reads.PhotoRow) -> str:
    """The path the client gave for the photo, else its id."""
    meta = _metadata(photo) or {}
    path = meta.get('image_path')
    return (
        path
        if isinstance(path, str) and path
        else public_image_id(photo.source_identifier, photo.image_id)
    )


def _clamp(score: float) -> float:
    return max(0.0, min(1.0, score))


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def _result_fields(photo: reads.PhotoRow, score: float) -> dict[str, Any]:
    return {
        'image_id': public_image_id(photo.source_identifier, photo.image_id),
        'image_path': image_path_of(photo),
        'score': _clamp(score),
        'metadata': _metadata(photo),
    }


async def _decode_guard[T](call: Awaitable[T]) -> T:
    """The engine's answer; a picture it cannot decode is the client's 400."""
    try:
        return await call
    except engine_inference.ImageRejectedError as exc:
        raise RequestRejectedError(400, 'Failed to decode image') from exc


async def _frame_matches(
    session: AsyncSession, vector: np.ndarray, top_k: int
) -> list[tuple[reads.PhotoRow, float]]:
    space = await embedding_space(Target.FRAME)
    core_encoder.require_frame_space(space.space_key)
    project = current_project_id()
    literal = vector_literal(vector.tolist())
    async with project_tx(session, project):
        flt = frame_filter(await view_filter(session, project))
        found = await search_space(
            session, project, space, literal, flt, depth=top_k, count_missing=False
        )
        photos = await reads.photos_by_keys(session, project, [h.item_key for h in found.hits])
    return [(photos[h.item_key], h.score) for h in found.hits if h.item_key in photos]


def _search_response(
    query_type: str,
    matches: Sequence[tuple[reads.PhotoRow, float]],
    min_score: float,
    started: float,
) -> SearchResponse:
    results = [
        SearchResult(**_result_fields(photo, score))
        for photo, score in matches
        if score >= min_score
    ]
    return SearchResponse(
        status='success',
        query_type=query_type,
        results=results,
        total_results=len(results),
        search_time_ms=_elapsed_ms(started),
    )


async def search_by_image(
    session: AsyncSession, image_bytes: bytes, top_k: int, min_score: float
) -> SearchResponse:
    """The photos nearest to the query photo in the frame space of ``core``."""
    started = time.perf_counter()
    vector = await _decode_guard(engine_inference.encode_image(image_bytes))
    matches = await _frame_matches(session, vector, top_k)
    return _search_response('image', matches, min_score, started)


async def search_by_text(
    session: AsyncSession, text: str, top_k: int, min_score: float, *, use_cache: bool
) -> SearchResponse:
    """The photos nearest to the text in the frame space of ``core`` (the text tower of
    ``OP_CORE_ENCODER``, run off the event loop before the session opens)."""
    started = time.perf_counter()
    vector = await asyncio.to_thread(InferenceService().encode_text, text, use_cache)
    matches = await _frame_matches(session, vector, top_k)
    return _search_response('text', matches, min_score, started)


def _query_face(faces: dict[str, Any], index: int) -> dict[str, Any]:
    face = faces['faces'][index]
    return {
        'box': face['box'],
        'landmarks': face['landmarks'],
        'score': float(face['score']),
        'quality': face.get('quality'),
    }


def _face_result(hit: Hit, face: reads.FaceRow, photo: reads.PhotoRow) -> FaceSearchResult:
    return FaceSearchResult(
        **_result_fields(photo, hit.score),
        face_id=to_wire(face.face_id),
        box=list(face.bbox),
        confidence=shown_confidence(face.det_score),
        person_id=None if face.person_id is None else str(face.person_id),
        person_name=face.person_name,
    )


async def search_by_face(
    session: AsyncSession, image_bytes: bytes, face_index: int, top_k: int, min_score: float
) -> FaceSearchResponse:
    """The faces nearest to one face of the query photo in the face space of ``core``."""
    started = time.perf_counter()
    found = await engine_inference.detect_faces(image_bytes, engine_inference.FACE_CONFIDENCE)
    if found.get('num_faces', 0) == 0:
        raise RequestRejectedError(400, 'No faces detected')
    if face_index >= found['num_faces']:
        raise RequestRejectedError(
            400, f'Face index {face_index} out of range (0-{found["num_faces"] - 1})'
        )
    space = await embedding_space(Target.FACE)
    project = current_project_id()
    literal = vector_literal(found['embeddings'][face_index].tolist())
    async with project_tx(session, project):
        flt = face_filter(await view_filter(session, project))
        hits = (
            await search_space(
                session, project, space, literal, flt, depth=top_k, count_missing=False
            )
        ).hits
        hits = [h for h in hits if h.score >= min_score]
        faces = await reads.faces_by_keys(session, project, [h.item_key for h in hits])
        photos = await reads.photos_by_keys(session, project, [f.photo_key for f in faces.values()])
    results = [
        _face_result(h, faces[h.item_key], photos[faces[h.item_key].photo_key])
        for h in hits
        if h.item_key in faces and faces[h.item_key].photo_key in photos
    ]
    return FaceSearchResponse(
        status='success',
        query_type='face',
        query_face=_query_face(found, face_index),
        results=results,
        total_results=len(results),
        search_time_ms=_elapsed_ms(started),
    )


def _object_class_not_indexed(class_id: int, category: DetectionCategory) -> RequestRejectedError:
    return RequestRejectedError(
        422,
        {
            'error': 'object_class_not_indexed',
            'message': (
                f'class {class_id} (category {category.value!r}) has no per-object index; '
                'only vehicles and people do. Use /search/image for whole-image similarity.'
            ),
        },
    )


async def _detect_objects(image_bytes: bytes) -> dict[str, Any]:
    plan = engine_inference.engine_plan(
        ['detect', 'embed_crops'], detector=await engine_inference.default_detector()
    )
    eng = await _decode_guard(
        engine_inference.run(image_bytes, plan, deadline_s=engine_inference.REQUEST_DEADLINE_S)
    )
    return engine_inference.detection_result(eng, with_crops=True)


def _query_object(
    found: dict[str, Any], index: int, class_id: int, category: DetectionCategory
) -> dict[str, Any]:
    boxes, scores = found.get('normalized_boxes', []), found.get('scores', [])
    return {
        'box': boxes[index].tolist() if len(boxes) > index else None,
        'class_id': class_id,
        'category': category.value,
        'score': float(scores[index]) if len(scores) > index else None,
    }


async def object_filter(session: AsyncSession, project: uuid.UUID, names: list[str]) -> FilterSql:
    """The items of these classes whose photo is visible and kept by the library's exclusion rules
    (a class the project has not registered names nothing, so nothing matches)."""
    ids = await reads.class_ids_of(session, project, names)
    if not ids:
        return FilterSql('FALSE', {})
    view = await view_filter(session, project)
    where = ['NOT s.excluded AND s.class_id = ANY(:obj_classes)', _PHOTO_VISIBLE]
    return FilterSql(
        ' AND '.join([*where, *view.on('s.photo_key')]), {**view.params, 'obj_classes': ids}
    )


def _object_result(hit: Hit, item: reads.ItemRow, photo: reads.PhotoRow) -> ObjectSearchResult:
    return ObjectSearchResult(
        **_result_fields(photo, hit.score),
        box=list(item.bbox),
        class_id=index_of_name(item.class_name),
        category=category_of_name(item.class_name).value,
    )


async def search_by_object(
    session: AsyncSession,
    image_bytes: bytes,
    box_index: int,
    top_k: int,
    min_score: float,
    class_filter: list[int] | None,
) -> ObjectSearchResponse:
    """The items nearest to one detected object of the query photo, among the items of its own
    category (vehicles or people) in the item space of ``core``."""
    started = time.perf_counter()
    found = await _detect_objects(image_bytes)
    if found['num_dets'] == 0:
        raise RequestRejectedError(400, 'No objects detected')
    if box_index >= found['num_dets']:
        raise RequestRejectedError(
            400, f'Box index {box_index} out of range (0-{found["num_dets"] - 1})'
        )
    class_id = int(found['classes'][box_index])
    category = category_of_index(class_id)
    if category is DetectionCategory.OTHER:
        raise _object_class_not_indexed(class_id, category)
    names = names_of_category(category)
    if class_filter:
        names = [n for n in names if n in names_of_indexes(class_filter)]
    space = await embedding_space(Target.ITEM)
    project = current_project_id()
    literal = vector_literal(found['box_embeddings'][box_index].tolist())
    async with project_tx(session, project):
        where = await object_filter(session, project, names)
        hits = (
            await search_space(
                session, project, space, literal, where, depth=top_k, count_missing=False
            )
        ).hits
        hits = [h for h in hits if h.score >= min_score]
        items = await reads.items_by_keys(session, project, [h.item_key for h in hits])
        photos = await reads.photos_by_keys(session, project, [i.photo_key for i in items.values()])
    results = [
        _object_result(h, items[h.item_key], photos[items[h.item_key].photo_key])
        for h in hits
        if h.item_key in items and items[h.item_key].photo_key in photos
    ]
    return ObjectSearchResponse(
        status='success',
        query_type='object',
        query_object=_query_object(found, box_index, class_id, category),
        results=results,
        total_results=len(results),
        search_time_ms=_elapsed_ms(started),
    )


def ocr_query(text: str, *, exact: bool) -> str | None:
    """The text-search query of the typed words: any word as a prefix (``fuzzy``) or the whole
    line as a phrase; ``None`` when the text holds no word."""
    words = _WORD.findall(text)
    if not words:
        return None
    return ' '.join(words) if exact else ' | '.join(f'{w}:*' for w in words)


def _ocr_result(photo: reads.PhotoRow, score: float, line: reads.OcrLine | None) -> OCRSearchResult:
    fields = _result_fields(photo, 0.0) | {'score': max(0.0, score)}
    return OCRSearchResult(
        **fields,
        matched_text='' if line is None else line.text,
        text_box=None if line is None else line.box_norm,
    )


async def search_by_ocr(
    session: AsyncSession, text: str, top_k: int, min_score: float, page: int, *, fuzzy: bool
) -> OCRSearchResponse:
    """The photos whose text matches, best ``ts_rank`` first, one page of ``top_k`` with each
    photo's best-matching line. A page deeper than :data:`OCR_MAX_DEPTH` photos is refused."""
    started = time.perf_counter()
    depth = (page + 1) * top_k
    if depth - top_k > OCR_MAX_DEPTH:
        raise RequestRejectedError(
            400,
            f'page {page} is deeper than the {OCR_MAX_DEPTH} photos a text search pages through',
        )
    query = ocr_query(text, exact=not fuzzy)
    project = current_project_id()
    if query is None:
        return OCRSearchResponse(
            status='success',
            query_type='ocr',
            query_text=text,
            results=[],
            total_results=0,
            search_time_ms=_elapsed_ms(started),
        )
    async with project_tx(session, project):
        view = await view_filter(session, project)
        plates = await identity_text_searchable(session, project)
        ranked = await reads.ocr_hits(
            session, project, query, exact=not fuzzy, min_score=min_score, limit=depth,
            plates=plates, view=view.where, view_params=view.params,
        )  # fmt: skip
        total = await reads.ocr_total(
            session, project, query, exact=not fuzzy, min_score=min_score,
            cap=OCR_MAX_DEPTH + top_k, plates=plates, view=view.where, view_params=view.params,
        )  # fmt: skip
        page_hits = ranked[page * top_k : depth]
        keys = [k for k, _score in page_hits]
        lines = await reads.ocr_best_lines(
            session, project, query, exact=not fuzzy, photo_keys=keys
        )
        photos = await reads.photos_by_keys(session, project, keys)
    results = [
        _ocr_result(photos[key], score, lines.get(key)) for key, score in page_hits if key in photos
    ]
    return OCRSearchResponse(
        status='success',
        query_type='ocr',
        query_text=text,
        results=results,
        total_results=total,
        search_time_ms=_elapsed_ms(started),
    )
