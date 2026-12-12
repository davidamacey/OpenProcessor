"""Curation router sub-module: the policy of plate text (``{P}`` is ``/curation/projects/{project}``).

``GET {P}/plate_text/policy`` answers the mode, the deployment ceiling and the effective mode;
``PUT {P}/plate_text/policy`` changes the mode; both are open to a library (Settings, Privacy). A library that turns to `off` has its stored
readings removed by the purge job the request queues (`purge_job_id`); a workspace keeps what is
stored until ``./openprocessor identity-text purge``.
"""

from __future__ import annotations

from fastapi import HTTPException

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._common import router
from src.schemas.curation.library_plate_text import (
    PlateTextErrorDetail,
    PlateTextPolicy,
    PlateTextPolicyUpdate,
)
from src.services.curation import plate_text_policy


TAG = 'Plate text'


@router.get('/plate_text/policy', response_model=PlateTextPolicy, tags=[TAG])
async def get_plate_text_policy(session: DbSessionDep) -> PlateTextPolicy:
    """The project's mode for plate text, the deployment ceiling and the lower of the two.
    A project with no policy yet reads as `raw`, revision 0: plate text is read by default."""
    return await plate_text_policy.get_policy(session, current_project_id())


@router.put(
    '/plate_text/policy',
    response_model=PlateTextPolicy,
    tags=[TAG],
    responses={409: {'model': PlateTextErrorDetail}, 422: {'model': PlateTextErrorDetail}},
)
async def put_plate_text_policy(
    session: DbSessionDep, body: PlateTextPolicyUpdate, _job_key: JobStartKey = None
) -> PlateTextPolicy:
    """Set the mode. The first call (`expected_revision` 0) creates the policy; later ones carry the
    revision they read (409 `revision_conflict` when it is stale). 422
    `plate_text_mode_above_ceiling` when the mode is above the deployment ceiling; 409
    `plate_text_unavailable` when a library asks for `raw` and the plate detector is not installed. A library that
    goes to `off` (the effective mode was not `off` before) queues the purge of its stored readings
    and answers the job in `purge_job_id` (null while another text job runs: the periodic check
    starts it); a workspace keeps stored readings until a purge. Takes an `Idempotency-Key`."""
    try:
        return await plate_text_policy.change_policy(session, current_project_id(), body)
    except plate_text_policy.PolicyRefusedError as exc:
        raise HTTPException(
            status_code=exc.status, detail={'error': exc.code, 'message': str(exc)}
        ) from exc
