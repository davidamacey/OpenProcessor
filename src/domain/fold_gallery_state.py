"""The inputs and outputs of the gallery folds: a photo, an entity, a membership and a face.

Pure values. The folds (:mod:`src.domain.fold_photo`, :mod:`src.domain.fold_entity`,
:mod:`src.domain.fold_face`) turn these and the live claims into the rows of ``photo_state``,
``entity_state``, ``membership_state`` and ``face_state``; the writers in
:mod:`src.db.repos.photo_state` and :mod:`src.db.repos.gallery_state` load the inputs and store the
outputs. A row is a function of the record alone, so a rebuild reproduces it, ``revision`` included
(the number of the subject's claims and the withdraws naming them, 15a section 2.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import datetime as dt
    import uuid


@dataclass(frozen=True)
class PhotoCaptureView:
    """What the file said (``photo_capture``): the base the photo's claims correct."""

    taken_local: dt.datetime | None = None
    taken_utc: dt.datetime | None = None
    offset_minutes: int | None = None
    time_source: str | None = None
    lat: float | None = None
    lon: float | None = None
    title: str | None = None
    caption: str | None = None


@dataclass(frozen=True)
class PhotoFileFacts:
    """What the metadata utility rule reads (:func:`src.domain.utility_metadata.utility_by_metadata`): the
    file's name and pixel size (``photos``) and the camera and software it carries (``photo_capture``)."""

    file_name: str | None
    width: int
    height: int
    camera_make: str | None = None
    camera_model: str | None = None
    software: str | None = None
    media_kind: str = 'photo'
    """``photos.media_kind``: a claim never changes it, so the fold only carries it into ``photo_state``."""


@dataclass(frozen=True)
class PhotoStateRow:
    """One photo's ``photo_state`` values; the writer keys it by the photo it folded."""

    taken_local: dt.datetime | None = None
    taken_utc: dt.datetime | None = None
    time_source: str | None = None
    lat: float | None = None
    lon: float | None = None
    location_source: str | None = None
    favourite: bool = False
    pick: str = 'none'
    hidden: bool = False
    """The person hid the photo, or locked it (a locked photo is hidden too)."""
    archived: bool = False
    trashed_at: dt.datetime | None = None
    title: str | None = None
    caption: str | None = None
    stack_pick_group: uuid.UUID | None = None
    """The stack (its ``lineage_id``) this photo is the person's chosen top of."""
    revision: int = 0
    utility_by_metadata: bool = False
    """The file says it is a screen capture or a scan (kept out of every created output)."""
    media_kind: str = 'photo'
    """``photo`` or ``video``, read from ``photos.media_kind`` (a registered video is a ``photos`` row)."""
    locked: bool = False
    """The newest live ``locked_set`` claim says the photo is in the person's locked folder."""
    locked_at: dt.datetime | None = None
    """The time of that claim."""
    trim: dict[str, float | int] | None = None
    """The span a person kept of a video: ``start_s``, ``end_s`` and the trim's ``revision`` (the number of its
    ``video_trim`` claims and their withdraws); ``None``: no live trim claim."""


@dataclass(frozen=True)
class EntityView:
    """An ``entities`` row: identity only. ``analyser_id`` is set when a machine made it, with the
    name the machine gave it (``machine_name``), the base a person's rename overrides."""

    entity_key: int
    entity_id: str
    kind: str
    analyser_id: int | None = None
    machine_name: str | None = None


@dataclass(frozen=True)
class EntityStateRow:
    """One entity's ``entity_state`` values. ``member_count`` is not a fold output: the membership
    writer moves it by the signed change under the entity lock; for a person it is the number of
    distinct photos holding a face the person owns, which the face writer recounts."""

    entity_key: int
    kind: str
    name: str | None = None
    name_key: str | None = None
    parent_key: int | None = None
    path: str | None = None
    description: str | None = None
    cover_photo_key: int | None = None
    sort: str | None = None
    hidden: bool = False
    merged_into: int | None = None
    state: str = 'active'
    revision: int = 0
    note: str | None = None
    """A person's note on an event, trip or memory (the newest live ``entity_note_set``)."""


@dataclass(frozen=True)
class BirthDateRow:
    """One ``person_details`` row's values (the newest live ``person_birth_date_set``); the writer keys it
    by the person it folded. A date with no year has ``year`` ``None``."""

    month: int
    day: int
    year: int | None = None


@dataclass(frozen=True)
class MembershipRow:
    """One ``membership_state`` row: a photo in an album, keyword or memory."""

    entity_key: int
    photo_key: int
    source: str
    """``human`` (a live ``member_added``) or ``machine`` (an edge, no human removal)."""
    position: float | None = None
    weight: float | None = None


@dataclass(frozen=True)
class FaceRef:
    """A face as a claim names it: its wire id and the photo that holds it."""

    face_id: str
    photo_key: int


@dataclass(frozen=True)
class EdgeView:
    """A machine link of a subject to an entity (``entity_edges``), with its analyser's name."""

    entity_key: int
    analyser_name: str
    weight: float | None = None


@dataclass(frozen=True)
class FaceStateRow:
    """One face's ``face_state`` values; the writer keys it by the face it folded."""

    person_state: str = 'unassigned'
    person_entity_key: int | None = None
    assign_score: float | None = None
    assign_source: str | None = None
