"""The face tracks job (``library_video_tracks``, chapter 14): the faces of one analysed video become tracks.

The tracker of the video engine numbered the faces (``faces.track_no``); this job writes the tracks of the
video (``video_face_tracks``: span, size, exemplar), folds the **exemplars only** into ``face_state`` (every
other face of a video stays out of every people count, search and review queue) and then places the exemplars
with :func:`~src.services.face_identity.assignment.assign_new_faces`, which also sets the video's
``face_grouping`` ledger row ``done``: until then a created output refuses the video while a person rule exists
(``INTERFACE.md`` fact 16). A video with no face is ``done`` at once. Idempotent: a re-run replaces the
video's tracks and keeps each track's exemplar.

Two transactions, in the lock order of the people service: the tracks and exemplar states (faces locked, rank
7), then the assignment (the people lock first). When another writer holds the people lock the assignment
leaves the video to the periodic assignment job, which reads the video's tracks as its readiness.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.config.project_context import current_project_key
from src.db.repos import person_faces, video_face_tracks as repo
from src.db.repos.analysers import LedgerEntry, face_grouping_analyser, record_ledger
from src.db.repos.faces import lock_faces
from src.db.repos.gallery_state import store_face_states
from src.db.repos.video_frames import track_base, video_facts
from src.domain.face_tracks import build_tracks
from src.services.face_identity.assignment import assign_new_faces
from src.services.jobs.bound import bound_job_project
from src.services.library.people import face_switch
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext


async def write_tracks(session: AsyncSession, project: uuid.UUID, photo_key: int) -> int:
    """Make the video's tracks and exemplar states; the number of tracks. A video with no face is done."""
    # the people lock first, then the faces (rank 7): the order the grouping, the assignment and a person's
    # erasure take them, so a purge that removes a track's faces never meets this job in a lock cycle
    await person_faces.lock_person_assign(session, current_project_key(), wait=True)
    faces = await repo.video_faces(session, photo_key)
    tracks, renumbered = build_tracks(faces, first_free=await track_base(session, photo_key) + 1)
    await lock_faces(session, [f.face_key for f in faces])
    await repo.replace_tracks(session, project, photo_key, tracks, renumbered)
    if tracks:
        await store_face_states(session, project, [t.exemplar_face_key for t in tracks])
    else:
        grouping = await face_grouping_analyser(session)
        await record_ledger(
            session, project, [LedgerEntry(photo_key, 'face_grouping', grouping, 'done')]
        )
    return len(tracks)


async def run_job(ctx: JobContext) -> JobResult:
    """The tracks of the video ``params['image_id']`` names."""
    async with bound_job_project(ctx) as project:
        if not face_switch.faces_on(await face_switch.library_values(project)):
            return JobResult({'skipped': 'face recognition is off for this library'})
        image_id = uuid.UUID(str(ctx.params['image_id']))
        async with ctx.session() as session:
            facts = await video_facts(session, project, image_id)
            if facts is None or facts.trashed or facts.analysed_at is None:
                return JobResult({'skipped': 'the video is gone, in the trash or not analyzed yet'})
            tracks = await write_tracks(session, project, facts.photo_key)
        placed = not tracks
        if tracks:
            async with ctx.session() as session:
                placed = not (await assign_new_faces(session, project, [facts.photo_key])).skipped
        return JobResult({'tracks': tracks, 'placed': placed})
