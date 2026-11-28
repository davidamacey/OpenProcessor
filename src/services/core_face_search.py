"""``/faces/search`` and ``/faces/identify`` on the built-in ``core`` library: a face of the query
photo against the face space of ``core`` (the face form of ``search_space``).

The query vectors come from the engine before any session opens (LANE_RULES 3.10). A hit is a
stored face with the person it is assigned to and its photo; a photo in the trash or hidden is
never a hit. The ids and the path of a photo are K1a's (:func:`public_image_id`, :func:`image_path_of`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.db.repos import core_reads as reads
from src.db.repos.vectors import vector_literal
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.person_identity import shown_confidence
from src.domain.wire_ids import public_image_id, to_wire
from src.services import engine_inference
from src.services.core_search import face_filter, image_path_of
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library.exclusion_filters import view_filter
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class FaceMatch:
    face_id: str
    image_id: str
    image_path: str
    score: float
    person_id: str | None
    person_name: str | None
    box: list[float]
    confidence: float


@dataclass(frozen=True)
class QueryFace:
    face: dict[str, Any]
    matches: list[FaceMatch]


def _query_face(face: dict[str, Any]) -> dict[str, Any]:
    return {
        'box': face['box'],
        'landmarks': face['landmarks'],
        'score': float(face['score']),
        'quality': face.get('quality'),
    }


async def _matches(
    session: AsyncSession, embedding: Sequence[float], top_k: int, min_score: float
) -> list[FaceMatch]:
    space = await embedding_space(Target.FACE)
    project = current_project_id()
    literal = vector_literal(list(embedding))
    async with project_tx(session, project):
        flt = face_filter(await view_filter(session, project))
        found = await search_space(
            session, project, space, literal, flt, depth=top_k, count_missing=False
        )
        hits = [h for h in found.hits if h.score >= min_score]
        faces = await reads.faces_by_keys(session, project, [h.item_key for h in hits])
        photos = await reads.photos_by_keys(session, project, [f.photo_key for f in faces.values()])
    matches = []
    for h in hits:
        face = faces.get(h.item_key)
        photo = None if face is None else photos.get(face.photo_key)
        if face is None or photo is None:
            continue
        matches.append(_face_match(h.score, face, photo))
    return matches


def _face_match(score: float, face: reads.FaceRow, photo: reads.PhotoRow) -> FaceMatch:
    return FaceMatch(
        face_id=to_wire(face.face_id),
        image_id=public_image_id(photo.source_identifier, photo.image_id),
        image_path=image_path_of(photo),
        score=max(0.0, min(1.0, score)),
        person_id=None if face.person_id is None else str(face.person_id),
        person_name=face.person_name,
        box=list(face.bbox),
        confidence=max(0.0, min(1.0, shown_confidence(face.det_score))),
    )


async def search_by_face(
    session: AsyncSession,
    image_bytes: bytes,
    *,
    face_index: int,
    top_k: int,
    min_score: float,
    confidence: float,
) -> QueryFace:
    """The chosen face of the query photo and the stored faces nearest to it.

    Raises:
        RequestRejectedError: 400 for a photo with no face or a ``face_index`` past the last one.
    """
    detected = await engine_inference.detect_faces(image_bytes, confidence)
    if detected['num_faces'] == 0:
        raise RequestRejectedError(400, 'No faces detected in query image')
    if face_index >= detected['num_faces']:
        raise RequestRejectedError(
            400, f'Face index {face_index} out of range (0-{detected["num_faces"] - 1})'
        )
    matches = await _matches(session, detected['embeddings'][face_index], top_k, min_score)
    return QueryFace(_query_face(detected['faces'][face_index]), matches)


async def identify_faces(
    session: AsyncSession, image_bytes: bytes, *, top_k: int, threshold: float, confidence: float
) -> list[QueryFace]:
    """For every face of the query photo: the face and its stored matches, best first."""
    detected = await engine_inference.detect_faces(image_bytes, confidence)
    return [
        QueryFace(
            _query_face(detected['faces'][i]),
            await _matches(session, detected['embeddings'][i], top_k, threshold),
        )
        for i in range(detected['num_faces'])
    ]
