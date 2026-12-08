"""Curation router sub-module: the policy of text on an object (``{P}`` is ``/curation/projects/{project}``).

``GET {P}/identity_text/policy`` answers the mode, the deployment ceiling and the effective mode;
``PUT {P}/identity_text/policy`` changes the mode; both are open to a library (Settings, Privacy). A library that turns to `off` has its stored
readings removed by the purge job the request queues (`purge_job_id`); a workspace keeps what is
stored until ``./openprocessor identity-text purge``.
"""

from __future__ import annotations

from fastapi import HTTPException

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._common import router
from src.schemas.curation.library_identity_text import (
    IdentityTextErrorDetail,
    IdentityTextPolicy,
    IdentityTextPolicyUpdate,
)
from src.services.curation import identity_text_policy


TAG = 'Text on objects'


@router.get('/identity_text/policy', response_model=IdentityTextPolicy, tags=[TAG])
async def get_identity_text_policy(session: DbSessionDep) -> IdentityTextPolicy:
    """The project's mode for text on an object, the deployment ceiling and the lower of the two.
    A project with no policy yet reads as `raw`, revision 0: text on an object is read by default."""
    return await identity_text_policy.get_policy(session, current_project_id())


@router.put(
    '/identity_text/policy',
    response_model=IdentityTextPolicy,
    tags=[TAG],
    responses={409: {'model': IdentityTextErrorDetail}, 422: {'model': IdentityTextErrorDetail}},
)
async def put_identity_text_policy(
    session: DbSessionDep, body: IdentityTextPolicyUpdate, _job_key: JobStartKey = None
) -> IdentityTextPolicy:
    """Set the mode. The first call (`expected_revision` 0) creates the policy; later ones carry the
    revision they read (409 `revision_conflict` when it is stale). 422
    `identity_text_mode_above_ceiling` when the mode is above the deployment ceiling; 409
    `identity_text_unavailable` when a library asks for `raw` and the plate detector is not installed. A library that
    goes to `off` (the effective mode was not `off` before) queues the purge of its stored readings
    and answers the job in `purge_job_id` (null while another text job runs: the periodic check
    starts it); a workspace keeps stored readings until a purge. Takes an `Idempotency-Key`."""
    try:
        return await identity_text_policy.change_policy(session, current_project_id(), body)
    except identity_text_policy.PolicyRefusedError as exc:
        raise HTTPException(
            status_code=exc.status, detail={'error': exc.code, 'message': str(exc)}
        ) from exc
