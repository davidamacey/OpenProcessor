"""Wire models of the internal ingest calls between the Rust front and ``api-py``
(``GET /internal/ingest/v1/projects/{slug}`` and ``POST /internal/ingest/v1/uploaded``,
chapter 1 interface sections 4.1 and 4.2). The routes are left out of the OpenAPI contract."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, model_validator


#: The front's per-call limit of items; ``src.clients.photo_path.MAX_ITEMS`` is the same number.
MAX_UPLOADED_PHOTOS = 512

_IMOHASH = re.compile(r'[0-9a-f]{32}')
_SHA256 = re.compile(r'[0-9a-f]{64}')


class ProjectKeyAnswer(BaseModel):
    """What the front needs to name a project: its integer key."""

    project_key: int


class UploadedPhoto(BaseModel):
    """One photo the front landed: its landing key and what the front measured of it."""

    model_config = ConfigDict(extra='forbid')

    index: int = Field(ge=0)
    key: str = Field(min_length=1)
    identifier: str = Field(min_length=1)
    extension: str
    size: int = Field(ge=0)
    imohash: str = Field(pattern=_IMOHASH.pattern)
    sha256: str = Field(pattern=_SHA256.pattern)


class UploadedRequest(BaseModel):
    """The body of ``POST /internal/ingest/v1/uploaded`` (interface section 4.2)."""

    model_config = ConfigDict(extra='forbid')

    project_key: int
    source: str = 'upload'
    run_id: str | None = None
    photos: list[UploadedPhoto] = Field(min_length=1, max_length=MAX_UPLOADED_PHOTOS)

    @model_validator(mode='after')
    def _photos_are_this_project_in_order(self) -> UploadedRequest:
        prefix = f'landing/{self.project_key}/'
        for position, photo in enumerate(self.photos):
            if photo.index != position:
                msg = (
                    f'photos[{position}] has index {photo.index}; photos come in index order from 0'
                )
                raise ValueError(msg)
            if not photo.key.startswith(prefix):
                msg = f'photos[{position}].key {photo.key!r} is not a landing key of project {self.project_key}'
                raise ValueError(msg)
        return self
