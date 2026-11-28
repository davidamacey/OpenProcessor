"""Remove what face recognition found in a library: every face and person of one project.

``POST {L}/people/purge`` is the existing erasure of every face of one project, job ``library_erasure``
subject ``faces_all`` (:mod:`src.services.erasure.purges`): chunked, resumable, one at a time per project
(the kind's ``exclusive_group``) and audited with counts only by the runner. It is refused while face
recognition is on for the library (:func:`~src.services.library.people.face_switch.faces_on`), so a
grouping run never refills what a purge empties. The job itself stops, cleanly, if the switch is turned back
on while it runs (``purges.library_faces_on``), and the settings write refuses to turn it on meanwhile.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_people_reads as reads
from src.db.session import async_session_factory, project_tx
from src.domain import people_words as words
from src.schemas.curation.library_people import ForgetRequest, ForgetResponse
from src.services.erasure.kept import kept_answer
from src.services.jobs.service import start_job
from src.services.library import settings
from src.services.library.people.face_switch import faces_on
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

ERASURE_KIND = 'library_erasure'
FACES_ALL = 'faces_all'


async def purge_faces(project: uuid.UUID, request: ForgetRequest) -> ForgetResponse:
    """The counts of removing every face of the library and, with the confirmed count, the job that
    does it. ``confirm_count`` is the number of faces the person saw (a dry run serves it).

    Raises:
        RequestRejectedError: 409 ``faces_on`` while face recognition is on for the library, 409
            ``confirm_mismatch`` when the faces are not the number confirmed.
    """
    async with async_session_factory()() as session, project_tx(session, project):
        values = await settings.read_values(session, project)
        held = await reads.faces_held(session, project)
    if faces_on(values):
        raise rejection(409, 'faces_on', words.PURGE_WHILE_ON)
    if not request.dry_run and request.confirm_count != held.faces:
        raise rejection(
            409,
            'confirm_mismatch',
            words.purge_count_changed(held.faces, request.confirm_count or 0),
        )
    job_id = None
    if not request.dry_run:
        async with async_session_factory()() as session:
            started = await start_job(
                session,
                ERASURE_KIND,
                project,
                params={'subject': FACES_ALL, 'while_faces_off': True},
                requested_by='api',
            )
        job_id = str(started.job.id)
    return ForgetResponse(
        dry_run=request.dry_run,
        n_faces=held.faces,
        n_photos=held.photos,
        n_rules=0,
        n_memories=0,
        kept_for_models=kept_answer({}),
        job_id=job_id,
    )
