"""Group the library's faces into people: start a run, and say where grouping stands.

The work is lane L-P1's jobs (``src/services/face_identity``): a full run (``library_people_group``)
regroups every face, an incremental one (``library_people_assign``) places the faces ingest left
pending. Both share one exclusive group, so a second start while one runs is 409 ``job_busy``. The
status reads counts and the last finished job; the bands are the people service's own cosine
thresholds (:data:`src.domain.person_identity.AUTO_COSINE` places a face by itself,
:data:`~src.domain.person_identity.REVIEW_COSINE` up to it asks "same person?").
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.repos import library_people_reads as reads, person_faces
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.person_identity import AUTO_COSINE, REVIEW_COSINE
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_people import GroupingMode, GroupingRunRequest, GroupingStatus
from src.services.embedding_spaces.resolve import embedding_space
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

KIND_OF: Final[dict[GroupingMode, tuple[str, str]]] = {
    'full': ('library_people_group', 'Group all faces into people'),
    'incremental': ('library_people_assign', 'Place new faces'),
}
"""The job kind and label of each mode."""
GROUP_KIND, ASSIGN_KIND = KIND_OF['full'][0], KIND_OF['incremental'][0]


async def start_run(
    session: AsyncSession, project: uuid.UUID, body: GroupingRunRequest
) -> JobRefWire:
    """Queue a grouping run; ``session`` has no transaction open.

    An incremental run places faces next to people that exist, so on a library with no person yet it
    would do nothing: the full run starts instead (the answer's ``kind`` says which one ran).

    Raises:
        RequestRejectedError: 409 ``job_busy`` while a grouping or assignment job of the library is
            queued or running.
    """
    mode = body.mode
    if mode == 'incremental':
        async with project_tx(session, project):
            if not await person_faces.has_persons(session, project):
                mode = 'full'
    kind, label = KIND_OF[mode]
    started = await start_job(session, kind, project, requested_by='api')
    return JobRefWire(kind=kind, kind_label=label, id=str(started.job.id), label=label)


async def status(session: AsyncSession, project: uuid.UUID) -> GroupingStatus:
    """The faces and how many no person holds (each counted to the list cap), when grouping last finished, the cosine thresholds and the
    face model.

    Raises:
        EmbeddingSpaceError: 404 ``embedding_space_not_found`` when the library has no primary face
            space.
    """
    space = await embedding_space(Target.FACE)
    async with project_tx(session, project):
        total, unassigned = await reads.faces_counts(session, project)
        finished = await reads.last_grouping_finish(session, project, GROUP_KIND, ASSIGN_KIND)
    return GroupingStatus(
        last_run_at=None if finished is None else finished.isoformat(),
        faces_total=total.n,
        faces_total_capped=total.capped,
        faces_unassigned=unassigned.n,
        faces_unassigned_capped=unassigned.capped,
        faces_unassigned_unknown=unassigned.unknown,
        thresholds={'assign': AUTO_COSINE, 'suggest': REVIEW_COSINE},
        model=space.model_key,
    )
