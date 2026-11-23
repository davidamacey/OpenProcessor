"""The stored ``/persons`` routes on the built-in ``core`` library.

Thin adaptations of the library's people service (:mod:`src.services.library.people`): the same
person entities, the same grouping jobs, the same edit operations and the same erasure subject, so
the core routes and the library routes cannot disagree. This module only turns the library's
answers into the counts the core wire has always carried.

A ``person_id`` is the person's entity uuid (hyphenated). A person merged into another answers as
the person it was merged into; an unknown, deleted or forgotten one is 404.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.repos import core_people_reads as reads, library_people_reads as library_reads
from src.db.session import async_session_factory, project_tx
from src.domain.person_identity import GROUPING_FLOOR, MIN_PERSON_FACES
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_people import GroupingRunRequest, PeopleMergeRequest, PersonPatch
from src.services.jobs.service import start_job
from src.services.library.people import edits, grouping, listing
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

ERASURE_KIND = 'library_erasure'
PERSON_SUBJECT = 'person'
DETAIL_FACE_LIMIT = 1000
"""The most faces ``GET /persons/{person_id}`` lists; its ``face_count`` is always the true count."""


@dataclass(frozen=True)
class PersonSummaryRow:
    person_id: str
    name: str | None
    face_count: int
    reference_face_id: str | None


@dataclass(frozen=True)
class PersonFaceView:
    face_id: str
    image_id: str
    image_path: str
    box: list[float]
    confidence: float
    quality: float | None
    is_reference: bool
    indexed_at: str


@dataclass(frozen=True)
class PersonDetail:
    person_id: str
    name: str | None
    face_count: int
    faces: list[PersonFaceView]


@dataclass(frozen=True)
class DeleteOutcome:
    person_id: str
    faces: int
    delete_faces: bool
    job_id: str


@dataclass(frozen=True)
class GroupingResult:
    partition_id: str
    n_faces: int
    n_faces_capped: bool
    n_persons: int
    similarity_threshold: float
    min_faces_per_person: int
    created_at: str


def core_image_id(source_identifier: str | None, image_id: uuid.UUID) -> str:
    """The id a core client knows a photo by: the string it sent, else the content id (ruling M3)."""
    return source_identifier if source_identifier else to_wire(image_id)


async def list_persons(session: AsyncSession, limit: int) -> list[PersonSummaryRow]:
    """The persons with a photo, most photos first, each with its true face count."""
    project = current_project_id()
    sort = library_reads.PEOPLE_SORTS['photos']
    async with project_tx(session, project):
        rows = await library_reads.people_page(
            session, project, sort, include_hidden=False, named=None, after=None, limit=limit
        )
        counts = await reads.face_counts_of_persons(
            session, project, [r['entity_key'] for r in rows]
        )
    return [
        PersonSummaryRow(
            person_id=listing.person_wire(r['entity_id']),
            name=r['name'],
            face_count=counts.get(r['entity_key'], 0),
            reference_face_id=None if r['cover_face_id'] is None else to_wire(r['cover_face_id']),
        )
        for r in rows
    ]


async def person_detail(session: AsyncSession, person_id: str) -> PersonDetail:
    """One person with at most :data:`DETAIL_FACE_LIMIT` of its faces and the true face count."""
    project = current_project_id()
    async with project_tx(session, project):
        person = await listing.require_person(session, project, person_id)
        counts = await reads.face_counts_of_persons(session, project, [person.entity_key])
        faces = await reads.faces_of_person_page(
            session, project, person.entity_key, DETAIL_FACE_LIMIT
        )
    return PersonDetail(
        person_id=listing.person_wire(person.person_id),
        name=person.name,
        face_count=counts.get(person.entity_key, 0),
        faces=[
            PersonFaceView(
                face_id=to_wire(f.face_id),
                image_id=core_image_id(f.source_identifier, f.image_id),
                image_path=f.storage_key,
                box=list(f.bbox),
                confidence=f.det_score,
                quality=f.quality,
                is_reference=person.cover_face_id == f.face_id,
                indexed_at=f.indexed_at.isoformat(),
            )
            for f in faces
        ],
    )


async def _face_count(project: uuid.UUID, entity_key: int) -> int:
    async with async_session_factory()() as session, project_tx(session, project):
        counts = await reads.face_counts_of_persons(session, project, [entity_key])
    return counts.get(entity_key, 0)


async def rename_person(person_id: str, name: str) -> tuple[str, str, int]:
    """Name the person; returns its id, the stored name and the faces it holds.

    Raises:
        RequestRejectedError: 404 unknown person, 409 ``in_use`` while it is forgotten.
    """
    project = current_project_id()
    (person,) = await edits.live_people(project, [person_id])
    page = await edits.edit_person(
        project, person_id, PersonPatch(name=name, expected_revision=person.revision)
    )
    return page.person_id, page.name or name, await _face_count(project, person.entity_key)


async def merge_persons(source_id: str, target_id: str) -> tuple[str, str, int]:
    """Merge the source person into the target; returns both ids (the live ends) and the number
    of faces the source held before.

    Raises:
        RequestRejectedError: 400 for the same person twice, 404 unknown, 409 ``in_use``.
    """
    project = current_project_id()
    source, target = await edits.live_people(project, [source_id, target_id])
    if source.entity_key == target.entity_key:
        raise rejection(400, 'validation_failed', 'source and target person must be different')
    moved = await _face_count(project, source.entity_key)
    sid, tid = listing.person_wire(source.person_id), listing.person_wire(target.person_id)
    await edits.merge_people(
        project,
        PeopleMergeRequest(
            person_ids=[sid],
            into_person_id=tid,
            expected_revisions={sid: source.revision, tid: target.revision},
        ),
    )
    return sid, tid, moved


async def delete_person(person_id: str, *, delete_faces: bool) -> DeleteOutcome:
    """Queue the erasure of the person: with ``delete_faces`` its faces go too, else they stay and
    become unassigned. The counts are those known before the job.

    Raises:
        RequestRejectedError: 404 unknown person, 409 ``job_busy`` while an erasure of the library
            runs.
    """
    project = current_project_id()
    (person,) = await edits.live_people(project, [person_id])
    faces = await _face_count(project, person.entity_key)
    wire = listing.person_wire(person.person_id)
    async with async_session_factory()() as session:
        started = await start_job(
            session,
            ERASURE_KIND,
            project,
            params={
                'subject': PERSON_SUBJECT,
                'person_entity_id': wire,
                'keep_faces': not delete_faces,
            },
            requested_by='api',
        )
    return DeleteOutcome(wire, faces, delete_faces, str(started.job.id))


async def start_grouping() -> str:
    """Queue a full grouping run of the library's faces; returns the job id (409 ``job_busy``)."""
    async with async_session_factory()() as session:
        ref = await grouping.start_run(
            session, current_project_id(), GroupingRunRequest(mode='full')
        )
    return ref.id


async def grouping_result(session: AsyncSession) -> GroupingResult | None:
    """The last finished grouping run as the core wire shows it, ``None`` before the first run."""
    project = current_project_id()
    status = await grouping.status(session, project)
    async with project_tx(session, project):
        last = await reads.last_grouping_job(
            session, project, grouping.GROUP_KIND, grouping.ASSIGN_KIND
        )
        n_persons = await reads.persons_with_photos(session, project)
    if last is None:
        return None
    job_id, finished = last
    return GroupingResult(
        partition_id=str(job_id),
        n_faces=status.faces_total,
        n_faces_capped=status.faces_total_capped,
        n_persons=n_persons,
        similarity_threshold=GROUPING_FLOOR,
        min_faces_per_person=MIN_PERSON_FACES,
        created_at=(finished if finished.tzinfo else finished.replace(tzinfo=dt.UTC)).isoformat(),
    )
