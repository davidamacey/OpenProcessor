"""A face a person drew because the detector missed it, and the undo of that act.

``draw_face`` looks for the face in the drawn box: one call of the face branch at a low score floor
over the whole photo and over the box itself (the box grown by 0.4 of its side a side and enlarged to
the detector's input, the plan's ``faces.regions``); the detection that overlaps the box most, at least
:data:`~src.domain.face_draw.MIN_IOU`, is the face. When none does, the engine's template face of the
box (five points placed in the box at the detector's median proportions, aligned and embedded like any
face) still gives it a vector: the box-based alignment ArcFace pipelines fall back to when landmark
detection fails. Such a face keeps the drawn box and has no landmarks and no score, which is how its
vector is known to come from the box. Then in one transaction it writes the face row (analyser
``face_drawn``), its vector, the person (made by name when new) and a ``face_confirmed`` claim under
one operation of kind ``face_draw``. A confirmed face is a person's own: no grouping run moves it,
whether or not it has a vector. The engine runs with no session open.

Undo (:func:`undo_draw`) withdraws the operation's claims, refolds what they named, and deletes the face
with its vector, all in one transaction.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_key
from src.db.repos import (
    erasure,
    faces_drawn as repo,
    library_people_reads as reads,
    library_photo_reads as photo_reads,
)
from src.db.repos.claims import live_claims_of_operation
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.entities import create_entity
from src.db.repos.faces import face_keys_by_id
from src.db.repos.records import (
    lock_label_operation_status,
    new_label_operation_id,
    save_label_operation,
)
from src.db.repos.vectors import VectorRow, insert_vectors
from src.db.session import async_session_factory, project_tx
from src.domain import face_draw, people_words as words
from src.domain.box_overlap import iou
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_builders_entity import entity_created, entity_named
from src.domain.claim_builders_face import face_confirmed
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.face_geometry import side_px, yaw_deg
from src.domain.fold_gallery_state import FaceRef
from src.domain.library_operations import FACE_DRAW
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_people import PhotoFaceDrawn, PhotoFaceDrawRequest
from src.schemas.curation.library_photo_detail import PhotoFaceWire
from src.services import engine_inference
from src.services.curation.engine_detect import photo_file_for_key
from src.services.curation.image_serving import find_photo
from src.services.erasure.catalogue import vector_delete_statement
from src.services.library.people import edits, listing
from src.services.privacy.cover_redaction import faces_covered
from src.services.record import human
from src.services.record.apply import apply_gallery, gallery_scope
from src.services.rejections import rejection
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.photo_reads import PhotoSource

NEW_PERSON_SLOT = 'drawn'
"""The slot of the person a draw by name creates (``create_entity``): one new person per operation."""


@dataclass(frozen=True)
class _Detection:
    """What the engine gave for the drawn box: the detection's box, landmarks, score and quality
    (``None`` for the box's template face, whose box is the drawn one), and the face's vector."""

    box: list[float]
    landmarks: list[float] | None
    score: float | None
    quality: float | None
    vector: list[float]


async def _photo_file(source: PhotoSource) -> PhotoFile:
    """The photo as the engine reads it: from its stored content, or fingerprinted by the front when
    the row holds none yet (404 when its file is gone)."""
    if source.content_sha256 is not None:
        return PhotoFile(
            source.storage_key,
            ContentRef(source.size_bytes, source.imohash, source.content_sha256),
        )
    found = await photo_file_for_key(source.storage_key)
    if found is None:
        raise rejection(404, 'not_found', f'image {source.image_id} has no readable file')
    return found


async def _look_for_face(source: PhotoSource, box: list[float]) -> _Detection | None:
    """The detection the drawn box is, else the box's template face; ``None`` only when the engine
    embedded neither."""
    result = await engine_inference.detect_faces(
        await _photo_file(source), face_draw.DRAWN_FACE_CONFIDENCE, regions=[box]
    )
    faces, vectors = result['faces'], result['embeddings']
    detected = [i for i, f in enumerate(faces) if f['region'] is None]
    index = face_draw.best_match(box, [faces[i]['box'] for i in detected])
    if index is not None:
        i = detected[index]
        face = faces[i]
        return _Detection(
            face['box'], face['landmarks'], face['score'], face['quality'], vectors[i]
        )
    template = next((i for i, f in enumerate(faces) if f['region'] == 0), None)
    if template is None:
        return None
    return _Detection(list(box), None, None, None, vectors[template])


def _row(
    face_id: uuid.UUID, source: PhotoSource, box: list[float], found: _Detection | None
) -> repo.DrawnFace:
    """The face row: the detection's own numbers, or the drawn box and nothing the detector did not say."""
    if found is None or found.landmarks is None:
        return repo.DrawnFace(
            face_id, source.photo_key, box, None, None, None, None,
            side_px(box, source.width, source.height),
        )  # fmt: skip
    return repo.DrawnFace(
        face_id,
        source.photo_key,
        found.box,
        found.landmarks,
        found.score,
        found.quality,
        yaw_deg(found.landmarks, source.width, source.height),
        side_px(found.box, source.width, source.height),
    )


async def _store_vector(
    session: AsyncSession, project: uuid.UUID, face_key: int, vector: list[float]
) -> None:
    space = await get_primary_space(session, project, Target.FACE)
    if space is None:
        raise EmbeddingSpaceError(
            'embedding_space_not_found', f'{project} has no primary face space', status=404
        )
    await insert_vectors(
        session, project, current_project_key(), space, [VectorRow(face_key, vector)]
    )


@dataclass(frozen=True)
class _Written:
    op_id: uuid.UUID
    face_id: uuid.UUID
    box: list[float]
    person_id: uuid.UUID


async def _write(
    project: uuid.UUID,
    source: PhotoSource,
    box: list[float],
    found: _Detection | None,
    *,
    person: reads.PersonRow | None,
    name: str | None,
) -> _Written:
    """The face, its vector, the new person and the confirming claim, whole in one transaction under
    one ``face_draw`` operation; a refusal rolls everything back and leaves no operation."""
    async with async_session_factory()() as session, project_tx(session, project):
        op_id = await new_label_operation_id(session)
        face_id = uuid.uuid5(op_id, 'face')
        if person is None:
            made = await create_entity(
                session, project, 'person', op_id=str(op_id), slot=NEW_PERSON_SLOT
            )
            person_key, person_id = made.entity_key, uuid.UUID(made.entity_id)
        else:
            person_key, person_id = person.entity_key, person.person_id
        params = {
            'face': to_wire(face_id),
            'person': listing.person_wire(person_id),
            'n_photos': 1,
            'has_vector': found is not None,
        }
        await human.open_operation(
            session,
            project,
            kind=FACE_DRAW,
            created_by=human.LIBRARY_ONE_WRITER,
            params=params,
            op_id=op_id,
        )
        seen = await human.lock_gallery(
            session,
            project,
            human.GallerySubjects(
                photo_keys=(source.photo_key,), entity_keys=(person_key,), people=True
            ),
        )
        if seen.missing != human.GallerySubjects():
            raise rejection(404, 'not_found', 'the photo or the person is gone')
        analyser = await repo.drawn_analyser(session)
        row = _row(face_id, source, box, found)
        face_key = await repo.insert_face(session, project, analyser, row)
        if found is not None:
            await _store_vector(session, project, face_key, found.vector)
        ref = FaceRef(to_wire(face_id), source.photo_key)
        drafts = [
            face_confirmed(ref, person_key=person_key, person_entity_id=person_id, op_id=str(op_id))
        ]
        if person is None:
            drafts = [
                entity_created(person_key, kind='person', name=name, op_id=str(op_id)),
                entity_named(person_key, name=name or '', op_id=str(op_id)),
                *drafts,
            ]
        await apply_gallery(
            session,
            project,
            claims=drafts,
            scope=gallery_scope(drafts, face_keys={ref.face_id: face_key}),
        )
        await save_label_operation(
            session,
            project,
            op_id,
            status='written',
            params={**params, 'count': len(drafts), 'finished_at': now_iso()},
        )
    return _Written(op_id, face_id, list(row.bbox), person_id)


_PERSON_STATES = frozenset({'assigned', 'confirmed'})


async def _refuse_a_duplicate(project: uuid.UUID, source: PhotoSource, box: list[float]) -> None:
    """409 ``face_exists`` naming the person when the photo holds a face at an overlap of at least
    :data:`~src.domain.face_draw.DUPLICATE_IOU` with ``box``: one read of the photo's faces by key
    (``ix_faces_photo_key``)."""
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await photo_reads.photo_faces(session, project, source.photo_key)
        for face in stored:
            if iou(box, face['bbox']) < face_draw.DUPLICATE_IOU:
                continue
            key = face['person_entity_key']
            name = None
            if key is not None and face['person_state'] in _PERSON_STATES:
                ends = await photo_reads.merged_person_ends(session, project, [key])
                name = ends[key][1] if key in ends else None
            raise rejection(409, 'face_exists', words.face_exists(name))


async def draw_face(
    project: uuid.UUID, image_id: str, request: PhotoFaceDrawRequest
) -> PhotoFaceDrawn:
    """``POST {L}/photos/{image_id}/faces``: the face in the box, given to the person (or to a new
    person named ``name``).

    Raises:
        RequestRejectedError: 404 for an unknown photo or person, 409 ``in_use`` for a person being
            forgotten, 409 ``face_exists`` for a box on a face the photo holds, 422 for a name with no letter, 400 for a picture the engine cannot decode, 503
            when the engine is down.
    """
    async with async_session_factory()() as session:
        source = await find_photo(session, project, image_id)
    person: reads.PersonRow | None = None
    name: str | None = None
    if request.person_id is not None:
        (person,) = await edits.live_people(project, [request.person_id])
    else:
        try:
            name = face_draw.tidy_name(request.name or '')
        except ValueError as exc:
            raise rejection(422, 'validation_failed', str(exc)) from exc
    await _refuse_a_duplicate(project, source, request.box)
    found = await _look_for_face(source, request.box)
    written = await _write(project, source, request.box, found, person=person, name=name)
    async with async_session_factory()() as session, project_tx(session, project):
        live = await listing.require_person(
            session, project, listing.person_wire(written.person_id)
        )
        covered = await faces_covered(session, project)
    card = listing.card_of(live, faces_covered=covered)
    return PhotoFaceDrawn(
        face=PhotoFaceWire(
            face_id=to_wire(written.face_id),
            box=written.box,
            person_id=card.person_id,
            name=card.name,
        ),
        person=card,
        has_vector=found is not None,
        sentence=words.face_added(card.name) if found is not None else words.no_vector(card.name),
        op_id=str(written.op_id),
    )


async def undo_draw(project: uuid.UUID, op_id: uuid.UUID, params: dict[str, Any]) -> int:
    """Undo a ``face_draw``: withdraw its claims (the face, and the person it made), refold what they
    named, then delete the face with its vector, whole in one transaction. Returns the faces removed.

    Raises:
        RequestRejectedError: ``409 already_undone`` when another request undid it first (the status
            is read again under a row lock).
    """
    async with async_session_factory()() as session, project_tx(session, project):
        if await lock_label_operation_status(session, project, op_id) != 'written':
            raise rejection(409, 'already_undone', f'{op_id} was already undone')
        faces = await face_keys_by_id(session, project, [params['face']])
        claims = await live_claims_of_operation(session, str(op_id), limit=human.CHUNK)
        seen = await human.lock_gallery(
            session,
            project,
            human.GallerySubjects(
                tuple(sorted({c.photo_key for c in claims if c.photo_key is not None})),
                tuple(sorted({c.entity_key for c in claims if c.entity_key is not None})),
                tuple(sorted(faces.values())),
                people=True,
            ),
        )
        face_keys = {ref.face_id: key for key, ref in seen.faces.items()}
        await apply_gallery(
            session,
            project,
            claims=[withdraw_claim(c.claim_id, op_id=str(op_id)) for c in claims],
            scope=gallery_scope((), claims, face_keys=face_keys),
        )
        removed = 0
        for key in sorted(seen.faces):
            await _delete_with_vector(session, project, key)
            removed += 1
        await save_label_operation(
            session,
            project,
            op_id,
            status='undone',
            params=params,
            undone_at=dt.datetime.now(dt.UTC),
        )
    return removed


async def _delete_with_vector(session: AsyncSession, project: uuid.UUID, face_key: int) -> None:
    spaces = await erasure.vector_spaces(session, project)
    await erasure.delete_vectors(
        session,
        [
            (vector_delete_statement(current_project_key(), target, space), [face_key])
            for target, space in spaces
            if target == Target.FACE.value
        ],
    )
    await repo.delete_face(session, project, face_key)
