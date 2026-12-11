"""Wire models of ``POST /uploads/direct/{upload_id}/finish``: the files are in the bucket, ingest them.

The request carries no key, size or type: the key is computed from the bound project and the
upload id, and the size and type are read from the store. It does carry each photo's own name
(``identifier``), the one the byte upload takes as ``image_paths``: it is what the library stores
and answers as ``source_identifier``. The answer's ``ingest`` field
(the ``/ingest/objects`` answer) lives beside the route, because that model is a router model.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.curation.processing import StageOverride


# The finish of a file is named by the index the sign answer gave it.
UPLOAD_ID_PATTERN = r'^[0-9a-f]{32}$'
# A multipart file has at most this many parts (the card's bound; 16 MiB each at most).
MAX_PARTS_PER_FILE = 64
# The byte upload takes any non-empty identifier; a bound keeps a stored name finite.
MAX_IDENTIFIER_LENGTH = 2048

RejectedError = Literal['not_found', 'too_large', 'bad_type', 'bad_parts', 'failed']


class DirectUploadFinishPart(BaseModel):
    """One uploaded part: its number and the ``ETag`` the store answered to its ``PUT``."""

    model_config = ConfigDict(extra='forbid')

    number: int = Field(ge=1, le=MAX_PARTS_PER_FILE)
    etag: str = Field(min_length=1, max_length=256)


class DirectUploadFinishFile(BaseModel):
    """One file of the sign answer. ``name`` gives the file's extension; ``identifier`` is the
    photo's own name (the byte upload's client identifier). ``multipart_id`` and ``parts`` are both
    set for a multipart file and both null for a POST file."""

    model_config = ConfigDict(extra='forbid')

    index: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=255)
    identifier: str = Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)
    multipart_id: str | None = Field(default=None, min_length=1, max_length=1024)
    parts: list[DirectUploadFinishPart] | None = Field(
        default=None, min_length=1, max_length=MAX_PARTS_PER_FILE
    )

    @model_validator(mode='after')
    def _multipart_fields_go_together(self) -> Self:
        if (self.multipart_id is None) != (self.parts is None):
            raise ValueError('multipart_id and parts are both set or both null')
        return self


class DirectUploadFinishRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    # The served per-request count limit applies on top (GET /ingest/config ``upload``).
    files: list[DirectUploadFinishFile] = Field(min_length=1, max_length=10_000)
    # The byte upload's ``source`` form field: what the library records as the photos' source.
    source: str = Field(default='upload', min_length=1, max_length=120)
    stages: StageOverride | None = Field(
        default=None,
        description='The stages this upload skips; see `stages` of `POST .../ingest/bulk`.',
    )

    @model_validator(mode='after')
    def _indexes_are_unique(self) -> Self:
        indexes = [f.index for f in self.files]
        if len(set(indexes)) != len(indexes):
            raise ValueError('file indexes must be unique')
        return self


class DirectUploadRejected(BaseModel):
    """A file that did not reach the ingest, and why."""

    index: int
    name: str
    error: RejectedError
