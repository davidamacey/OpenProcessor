"""Wire models of the internal ingest calls between the Rust front and ``api-py``
(``POST /internal/ingest/v1/projects/{slug}/upload_check`` and ``POST /internal/ingest/v1/uploaded``,
chapter 1 interface sections 4.1 and 4.2). The routes are left out of the OpenAPI contract."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.accepted_formats import extensions_of_kind
from src.schemas.curation.processing import StageOverride, VideoChoiceBody


#: The front's per-call limit of items; ``src.clients.photo_path.MAX_ITEMS`` is the same number.
MAX_UPLOADED_PHOTOS = 512

_VIDEO_EXTENSIONS = frozenset(extensions_of_kind('video'))
_IMOHASH = re.compile(r'[0-9a-f]{32}')
_SHA256 = re.compile(r'[0-9a-f]{64}')


class ProjectKeyAnswer(BaseModel):
    """What the front needs to name a project: its integer key, and (from ``upload_check``) how many
    bytes its owner may still upload; ``None`` is no limit."""

    project_key: int
    bytes_left: int | None = None


class ShareTargetRequest(BaseModel):
    """The body of the two ``.../share_target`` calls: how many bytes the front saw declared for the body
    (its ``Content-Length``), ``None`` when none was declared."""

    model_config = ConfigDict(extra='forbid')

    declared_bytes: int | None = Field(default=None, ge=0)


class ShareTargetAnswer(ProjectKeyAnswer):
    """What the front needs to read a share upload: the library's key and what may still be taken. ``bytes_left``
    is the smaller of the link's remaining bytes and the library owner's quota left; ``files_left`` is the
    link's remaining files. ``None`` is no limit."""

    files_left: int | None = None


class UploadedPhoto(BaseModel):
    """One photo the front landed: its landing key and what the front measured of it."""

    model_config = ConfigDict(extra='forbid')

    index: int = Field(
        ge=0,
        description=(
            "The photo's send index: its place in the client's form. A photo refused before the hand over "
            'leaves a gap, so the indexes rise but need not run 0..n-1.'
        ),
    )
    key: str = Field(min_length=1)
    identifier: str = Field(min_length=1)
    extension: str
    size: int = Field(ge=0)
    imohash: str = Field(pattern=_IMOHASH.pattern)
    sha256: str = Field(pattern=_SHA256.pattern)
    stages: StageOverride | None = Field(
        default=None,
        description=(
            "The stages this photo skips (`false` each), narrowing the request's set, which narrows the "
            "project's choice; the front fills it from the form's `stages_by_file`. A photo only."
        ),
    )
    video: VideoChoiceBody | None = Field(
        default=None,
        description=(
            "The choice this video asks for, narrowing the library's video choice (it never widens it); the front "
            "fills it from the form's `stages_by_file`. A video only."
        ),
    )

    @model_validator(mode='after')
    def _a_set_matches_the_kind_of_file(self) -> UploadedPhoto:
        is_video = self.extension.lower() in _VIDEO_EXTENSIONS
        if self.video is not None and not is_video:
            msg = f'photo {self.index} is not a video: it has no per-file video choice'
            raise ValueError(msg)
        if self.stages is not None and is_video:
            msg = f'video {self.index} has no per-file photo stage set: send its `video` choice'
            raise ValueError(msg)
        return self


class CoreOptions(BaseModel):
    """What the core ``/ingest`` routes send besides the photos: the client's ids and the request's
    switches, exactly as the form carried them (``image_ids`` has one entry per image of the form).
    The front fills it only for the core dialect; a call without it is a workspace upload. A switch the form did
    not carry is ``None``: the library's own processing choice decides; ``False`` skips the stage for this
    request; ``True`` is refused (422 ``processing_invalid``, ``stage_not_in_choice``) for a stage the choice has off."""

    model_config = ConfigDict(extra='forbid')

    image_ids: list[str | None] = Field(default_factory=list)
    image_paths: list[str | None] = Field(default_factory=list)
    metadata: str | None = None
    skip_duplicates: bool = True
    detect_near_duplicates: bool | None = None
    enable_ocr: bool | None = None
    enable_detection: bool | None = None
    enable_faces: bool | None = None
    enable_clip: bool | None = None
    defer_heavy_ops: bool = False


class UploadedRequest(BaseModel):
    """The body of ``POST /internal/ingest/v1/uploaded`` (interface section 4.2)."""

    model_config = ConfigDict(extra='forbid')

    project_key: int
    source: str = 'upload'
    run_id: str | None = None
    photos: list[UploadedPhoto] = Field(min_length=1, max_length=MAX_UPLOADED_PHOTOS)
    stages: StageOverride | None = None
    options: CoreOptions | None = None

    @model_validator(mode='after')
    def _photos_are_this_project_in_order(self) -> UploadedRequest:
        prefix = f'landing/{self.project_key}/'
        previous = -1
        for position, photo in enumerate(self.photos):
            if photo.index <= previous:
                msg = (
                    f'photos[{position}] has index {photo.index} after {previous}; '
                    'photos come in rising index order'
                )
                raise ValueError(msg)
            previous = photo.index
            if not photo.key.startswith(prefix):
                msg = f'photos[{position}].key {photo.key!r} is not a landing key of project {self.project_key}'
                raise ValueError(msg)
        if self.options is not None and any(
            photo.index >= len(self.options.image_ids) for photo in self.photos
        ):
            msg = 'options.image_ids has no entry for a photo'
            raise ValueError(msg)
        if self.options is not None and any(
            photo.stages is not None or photo.video is not None for photo in self.photos
        ):
            msg = 'a core upload carries its switches in options; it has no per-photo stage sets'
            raise ValueError(msg)
        return self


class CoreCandidate(BaseModel):
    """A stored photo above the near-duplicate cut."""

    image_id: str
    cosine: float


class CorePhoto(BaseModel):
    """What the core answer needs of one photo handed over, aligned with ``results``."""

    status: Literal['success', 'duplicate', 'failed']
    image_id: str
    imohash: str | None = None
    error: str | None = None
    existing_image_id: str | None = None
    existing_image_path: str | None = None
    """The stored photo's client path, else its client id, else its content id."""
    num_detections: int = 0
    num_faces: int = 0
    vehicles: int = 0
    people: int = 0
    frame_vector: bool = False
    ocr_texts: int | None = None
    """Whole-photo text lines; ``None`` when the text branch did not run."""
    ocr_text: str = ''
    candidates: list[CoreCandidate] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    refreshed: bool = False
    """The file was edited in place: the photo kept its id and user state and was read again."""
    human_geometry_kept: int = 0
    """With a refresh whose geometry changed: the human boxes and faces kept where they were."""


class CoreBatch(BaseModel):
    """The core part of the answer of ``uploaded`` (only when the call carried ``options``)."""

    faces_enabled: bool
    photos: list[CorePhoto]
