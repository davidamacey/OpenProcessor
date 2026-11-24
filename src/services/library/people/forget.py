"""Forget a person: the counts, then the erasure job.

The people service only counts and asks; the erasure runner (job ``library_erasure``, subject
``person``) does the work: it deletes the faces of the person and of every person merged into it with
their vectors, files, constraints, operations and the person's rows, and rewrites the smart-album
rules that name it to ``forgotten`` (src/services/erasure/runner.py). The photos and their other faces
stay. Once the job is started, the exclusion rules naming the person or one merged into it are
deleted, with the decisions under them. The answer carries the dry run's counts or the job to follow; the person is 404 once it is gone.

A forget and a trash empty are separate erasure jobs (``exclusive_group`` ``library_erasure`` lets one run
per project at a time); both lock photos and faces in key order, so they never deadlock. A forgotten
person never reaches the copies other projects hold (``kept_for_models`` is the empty answer) and no
memory exists before chapter 5 (``n_memories`` is 0).
"""

from __future__ import annotations

import uuid

from src.db.repos import library_people_reads as reads
from src.db.repos.erasure import entity_ids
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_people import ForgetRequest, ForgetResponse
from src.services.erasure.kept import kept_answer
from src.services.face_identity.persons import faces_of_person, person_chain
from src.services.jobs.service import start_job
from src.services.library.exclusions import delete_rules_of_person
from src.services.library.people import edits
from src.services.library.people.listing import person_wire
from src.services.rejections import rejection


ERASURE_KIND = 'library_erasure'
PERSON_SUBJECT = 'person'


async def forget_person(
    project: uuid.UUID, person_id: str, request: ForgetRequest
) -> ForgetResponse:
    """The counts of forgetting the person and, with a confirmed count, the job that does it.
    ``confirm_count`` is the person's face count the person saw.

    Raises:
        RequestRejectedError: 404 for an unknown or forgotten person, 409 ``in_use`` while a forget
            of it runs, 409 ``confirm_mismatch`` when the faces are not the number confirmed.
    """
    (person,) = await edits.live_people(project, [person_id])
    async with async_session_factory()() as session, project_tx(session, project):
        faces = await faces_of_person(session, project, person.entity_key)
        keys = await person_chain(session, project, person.entity_key)
        n_rules = await reads.albums_naming_people(
            session, project, await entity_ids(session, project, keys)
        )
    if not request.dry_run and request.confirm_count != faces.n_faces:
        raise rejection(
            409,
            'confirm_mismatch',
            f'the person has {faces.n_faces} faces now, not {request.confirm_count}',
        )
    job_id = None
    if not request.dry_run:
        async with async_session_factory()() as session:
            started = await start_job(
                session,
                ERASURE_KIND,
                project,
                params={
                    'subject': PERSON_SUBJECT,
                    'person_entity_id': person_wire(person.person_id),
                    'keep_faces': False,
                },
                requested_by='api',
            )
        job_id = str(started.job.id)
        async with async_session_factory()() as session, project_tx(session, project):
            await delete_rules_of_person(session, project, keys)
    return ForgetResponse(
        dry_run=request.dry_run,
        n_faces=faces.n_faces,
        n_photos=faces.n_photos,
        n_rules=n_rules,
        n_memories=0,
        kept_for_models=kept_answer({}),
        job_id=job_id,
    )
