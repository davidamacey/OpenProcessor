"""``POST /uploads/direct/{upload_id}/finish``: ingest the files a direct upload put in the bucket.

The sign route is :mod:`src.routers.curation.direct_upload`; the flow is
:mod:`src.services.curation.direct_upload_finish`.
"""

from __future__ import annotations

from fastapi import Path
from pydantic import BaseModel

from src.core.disk_space import DISK_GUARD
from src.routers.curation._common import RegistryDep, router
from src.routers.curation._common_models import CurationBatchIngestResponse, object_outcome_response
from src.schemas.curation.direct_upload_finish import (
    UPLOAD_ID_PATTERN,
    DirectUploadFinishRequest,
    DirectUploadRejected,
)
from src.services.curation.direct_upload_finish import finish_direct_upload
from src.services.curation.ingest_service_factory import get_ingest_service


class DirectUploadFinishResponse(BaseModel):
    """What the ingest did with the files that passed (the ``/ingest/objects`` answer) and the
    files that never reached it. It sits here, not in ``src/schemas``, because ``ingest`` is a
    router model."""

    ingest: CurationBatchIngestResponse
    rejected: list[DirectUploadRejected]


@router.post(
    '/uploads/direct/{upload_id}/finish',
    dependencies=[DISK_GUARD],
    response_model=DirectUploadFinishResponse,
)
async def curation_finish_direct_upload(
    body: DirectUploadFinishRequest,
    registry: RegistryDep,
    upload_id: str = Path(pattern=UPLOAD_ID_PATTERN),
) -> DirectUploadFinishResponse:
    """Complete the multipart files, check each object's size and type in the store, ingest the
    ones that pass and delete the upload's incoming objects. A file that fails a check is listed in
    ``rejected`` with its reason; it never fails the request. 409 ``direct_upload_off`` unless
    ``OP_UPLOAD_DIRECT`` is on and the store is a bucket; 422 past the served upload limits
    (``GET /ingest/config``) and for an ``upload_id`` that is not 32 lowercase hex digits."""
    service = await get_ingest_service(registry, stages=body.stages)
    outcome = await finish_direct_upload(upload_id, body.files, service, body.source)
    return DirectUploadFinishResponse(
        ingest=object_outcome_response(outcome.ingest), rejected=outcome.rejected
    )
