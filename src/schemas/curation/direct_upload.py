"""Wire models of ``POST /uploads/direct``: the browser asks to send files straight to the bucket.

The answer holds everything the finish request sends back (per file its ``index`` and, for a
multipart file, the ``multipart_id`` and the part numbers): the server keeps no state between sign
and finish. URLs and form fields are bearer credentials until they expire.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


# A MIME type as a browser reports it (``type/subtype``); the policy pins it exactly.
CONTENT_TYPE_PATTERN = (
    r'^[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,126}/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,126}$'
)


class DirectUploadFileRequest(BaseModel):
    """One file the browser will send. ``name`` gives only the extension (lowercased); the key is
    the server's."""

    model_config = ConfigDict(extra='forbid')

    name: str = Field(min_length=1, max_length=1024)
    size: int = Field(ge=1, description='bytes; the signature fixes the upload to this size')
    content_type: str = Field(pattern=CONTENT_TYPE_PATTERN, max_length=255)


class DirectUploadSignRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    # The served per-request count limit applies on top (GET /ingest/config ``upload``).
    files: list[DirectUploadFileRequest] = Field(min_length=1, max_length=10_000)


class DirectUploadPost(BaseModel):
    """A presigned POST: send ``fields`` then the file as ``multipart/form-data`` to ``url``."""

    url: str
    fields: dict[str, str]


class DirectUploadPostFile(BaseModel):
    index: int
    key: str
    post: DirectUploadPost


class DirectUploadPart(BaseModel):
    number: int
    # A presigned ``PUT``; the body must be exactly the part's bytes (its length is signed).
    url: str


class DirectUploadMultipartFile(BaseModel):
    index: int
    key: str
    multipart_id: str
    # Every part but the last is this many bytes.
    part_size: int
    parts: list[DirectUploadPart]


class DirectUploadSignResponse(BaseModel):
    upload_id: str = Field(pattern=r'^[0-9a-f]{32}$')
    expires_at: datetime
    files: list[DirectUploadPostFile | DirectUploadMultipartFile]
