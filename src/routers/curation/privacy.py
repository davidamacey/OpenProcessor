"""Curation router sub-module: the privacy settings (``{P}`` is ``/curation/projects/{project}``).

``GET {P}/privacy`` answers the plate mode, the deployment ceiling and the effective mode, the display action of
faces and plates on each surface, and a library's face switch (read only); ``PUT {P}/privacy`` replaces them. Both are
open to a library (Settings, Privacy). A library that turns plates to `off` has its stored plate text removed by the
purge job the request queues (`purge_job_id`); one that turns them back on has its plate pass started; a workspace
keeps what is stored until ``./openprocessor plate-text purge``.
"""

from __future__ import annotations

from fastapi import HTTPException

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._common import router
from src.schemas.curation.privacy import PrivacyErrorDetail, PrivacySettings, PrivacyUpdate
from src.services.curation import privacy_policy


TAG = 'Privacy'


@router.get('/privacy', response_model=PrivacySettings, tags=[TAG])
async def get_privacy(session: DbSessionDep) -> PrivacySettings:
    """The project's plate mode, the deployment ceiling and the lower of the two, the display action of faces and
    plates on each surface, and a library's own face switch (null for a workspace). A project with no row yet reads as
    plate mode `raw` (plates are read by default) with every action `show`, revision 0."""
    return await privacy_policy.get_policy(session, current_project_id())


@router.put(
    '/privacy',
    response_model=PrivacySettings,
    tags=[TAG],
    responses={409: {'model': PrivacyErrorDetail}, 422: {'model': PrivacyErrorDetail}},
)
async def put_privacy(
    session: DbSessionDep, body: PrivacyUpdate, _job_key: JobStartKey = None
) -> PrivacySettings:
    """Replace the plate mode, its retention and all six display actions. The first call (`expected_revision` 0)
    creates the row; later ones carry the revision they read (409 `revision_conflict` when it is stale). 422
    `plate_text_mode_above_ceiling` when the mode is above the deployment ceiling; 409 `plate_text_unavailable` when
    a library asks for `raw` and the plate detector is not installed. A library that goes to `off` (the effective
    mode was not `off` before) queues the purge of its stored plate text and answers the job in `purge_job_id`
    (null while another text job runs: the periodic check starts it); one that goes back to `raw` has its plate pass
    started. A workspace keeps stored readings until a purge. A library's face switch is not set here: use
    `PATCH {L}/settings`. Takes an `Idempotency-Key`."""
    try:
        return await privacy_policy.change_policy(session, current_project_id(), body)
    except privacy_policy.PolicyRefusedError as exc:
        raise HTTPException(
            status_code=exc.status, detail={'error': exc.code, 'message': str(exc)}
        ) from exc
