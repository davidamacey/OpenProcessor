"""``POST /uploads/direct``: sign a direct upload of photos into the store's bucket.

The bytes never pass through the API host; the flow is :mod:`src.services.curation.direct_upload`.
The finish route hands the landed objects to the ingest by object key.
"""

from __future__ import annotations

from src.routers._errors import server_error
from src.routers.curation._common import router
from src.schemas.curation.direct_upload import DirectUploadSignRequest, DirectUploadSignResponse
from src.services.curation.direct_upload import DirectUploadStoreError, sign_direct_upload


@router.post('/uploads/direct', response_model=DirectUploadSignResponse)
async def curation_sign_direct_upload(body: DirectUploadSignRequest) -> DirectUploadSignResponse:
    """Presigned requests for each file: a POST form up to 64 MiB, else one ``PUT`` URL per
    16 MiB part of a multipart upload; all expire after 15 minutes. 409 ``direct_upload_off``
    unless ``OP_UPLOAD_DIRECT`` is on and the store is a bucket; 422 past the served upload
    limits (``GET /ingest/config``)."""
    try:
        return await sign_direct_upload(body.files)
    except DirectUploadStoreError as exc:
        raise server_error(502, 'object store request failed', exc) from None
