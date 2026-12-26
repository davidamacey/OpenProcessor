"""The payload of each claim kind (15a section 3.3): typed, validated on write and on read.

``extra='forbid'`` and frozen: a payload says exactly what the person decided, nothing a writer
happened to carry along. The bbox of a payload is in image coordinates (``x1, y1, x2, y2``, each
in ``[0, 1]``) in the frame of the photo's decode (``subject_frame`` on the claim).
"""

from __future__ import annotations

import calendar
import datetime as dt
import uuid
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from src.config.region_state import RegionStatus
from src.domain.claim_kinds import ClaimKind
from src.domain.region_boxes import BOX_STATES
from src.domain.wire_ids import to_uuid


Box4 = tuple[float, float, float, float]

NOTE_MAX_CHARS = 2000
BIRTH_YEAR_MIN, BIRTH_YEAR_MAX = 1850, 2200

# The strings a person's class write can carry (the human ones, the bulk accept's and the import's).
HUMAN_LABEL_SOURCES: tuple[str, ...] = ('human', 'human_confirmed', 'new_class_proposal')
CLASS_LABEL_SOURCES: tuple[str, ...] = (*HUMAN_LABEL_SOURCES, 'human_bulk_accept', 'import')
CLASS_SET_VIA = Literal['single', 'batch', 'bulk_accept', 'resolve', 'import', 'combine']


def _checked_box(value: Box4) -> Box4:
    x1, y1, x2, y2 = value
    if not all(0.0 <= v <= 1.0 for v in value):
        msg = f'bbox {value} is outside [0, 1]'
        raise ValueError(msg)
    if x2 <= x1 or y2 <= y1:
        msg = f'bbox {value} is degenerate'
        raise ValueError(msg)
    return value


class Payload(BaseModel):
    # A payload holds a reading of plate text: a validation error must not print its input
    # (https://docs.pydantic.dev/latest/api/config/#pydantic.config.ConfigDict.hide_input_in_errors).
    model_config = ConfigDict(extra='forbid', frozen=True, hide_input_in_errors=True)


class BoxPayload(Payload):
    bbox: Box4

    @field_validator('bbox')
    @classmethod
    def _bbox_in_image(cls, value: Box4) -> Box4:
        return _checked_box(value)


class Origin(Payload):
    project: str
    crop_id: str
    image_id: str


class MachineClass(Payload):
    """The machine class that would have won when an item was frozen."""

    class_name: str
    class_id_hint: int | None = None
    source: str
    confidence: float | None = None


class ClassProfile(Payload):
    """``class_detector`` and ``class_detector_version`` of the wire item (M19)."""

    detector: str | None = None
    detector_version: str | None = None


class ItemDrawn(BoxPayload):
    request_id: str | None = None
    standalone_region: bool = False
    origin: Origin | None = None


class GeometrySet(BoxPayload):
    pass


class ClassSet(Payload):
    class_name: str = Field(min_length=1)
    class_id_hint: int | None = None
    label_source: str
    via: CLASS_SET_VIA
    labeler: str
    profile: ClassProfile = ClassProfile()

    @field_validator('label_source')
    @classmethod
    def _known_label_source(cls, value: str) -> str:
        if value not in CLASS_LABEL_SOURCES:
            msg = f'label_source {value!r} is not one of {CLASS_LABEL_SOURCES}'
            raise ValueError(msg)
        return value


class Empty(Payload):
    """restored, review_dismissed, review_restored, withdraw, trashed, untrashed."""


class HiddenOpinion(Payload):
    """One machine result a person's clear hid: the source and the analyser that made it."""

    source: str
    analyser_id: int


class ClassCleared(Payload):
    """A clear hides the opinions it saw, not the time before it: emptying and re-running the same
    analysers leaves the item cleared, and a newer model version shows its opinion (Q10)."""

    hidden: tuple[HiddenOpinion, ...] = ()


class Excluded(Payload):
    reason: str


class NeedsNewClass(Payload):
    note: str | None = None


class ClassMoved(Payload):
    partition_id: str
    cluster_uid: str


class VlmDismissed(Payload):
    class_name: str | None = None
    class_id_hint: int | None = None


class ProbeDismissed(Payload):
    class_name: str
    probe_analyser_id: int


class HoldoutFrozen(Payload):
    freeze_id: str
    # Required, nullable: ``None`` is "frozen as no class" (M1). A missing key is refused.
    machine_class: MachineClass | None


class AuditSampled(Payload):
    batch_id: str
    label_name: str
    label_source: str


class SeenItemBox(Payload):
    """The item's own box when the person edited its region boxes: a person's box was drawn against
    the crop they saw, so the item's box does not move under it (Q11)."""

    item_bbox: Box4

    @field_validator('item_bbox', check_fields=False)
    @classmethod
    def _item_bbox_in_image(cls, value: Box4) -> Box4:
        return _checked_box(value)


VERDICT_STATUSES: frozenset[str] = frozenset(
    {
        RegionStatus.NO_REGION_VISIBLE.value,
        RegionStatus.VERIFY_REJECTED.value,
        RegionStatus.FALSE_POSITIVE.value,
    }
)


class RegionStatusSet(SeenItemBox):
    # The verdict a person gave over a set with no box: ``no_region_visible``, or the named status
    # (``verify_rejected``, ``false_positive``) kept as said (Q7).
    status: str
    label_source: str
    region_seq: int = Field(ge=0)

    @field_validator('status')
    @classmethod
    def _status_is_a_verdict(cls, value: str) -> str:
        if value not in VERDICT_STATUSES:
            raise ValueError(f'status must be one of {sorted(VERDICT_STATUSES)}')
        return value


class BoxCreated(SeenItemBox):
    bbox: Box4
    state: str
    text: str | None = None
    region_seq: int = Field(ge=0)

    @field_validator('bbox')
    @classmethod
    def _bbox_in_image(cls, value: Box4) -> Box4:
        return _checked_box(value)

    @field_validator('state')
    @classmethod
    def _known_state(cls, value: str) -> str:
        return _box_state(value)


class BoxMoved(SeenItemBox):
    bbox: Box4
    bbox_correct: bool | None = None
    region_seq: int = Field(ge=0)

    @field_validator('bbox')
    @classmethod
    def _bbox_in_image(cls, value: Box4) -> Box4:
        return _checked_box(value)


class BoxStateSet(SeenItemBox):
    state: str
    rejection_reason: str | None = None
    region_seq: int = Field(ge=0)

    @field_validator('state')
    @classmethod
    def _known_state(cls, value: str) -> str:
        return _box_state(value)


class BoxTextSet(SeenItemBox):
    # An explicit empty text is a reading of "no text"; ``None`` is a reading a purge emptied: the
    # claim keeps its place (rank, pin, revisions, lock) and the fold takes no text from it.
    text: str | None
    region_seq: int = Field(ge=0)


class BoxDeleted(SeenItemBox):
    region_seq: int = Field(ge=0)


class CombineConflict(Payload):
    origins: tuple[str, ...]
    merged_origins: tuple[str, ...]


class DuplicateVerdict(Payload):
    """``id`` is the verdict's wire id (``NearDupDecisionView.id``, the ``DELETE`` path), minted at
    the act: the claim id is an integer key and never leaves the server."""

    id: uuid.UUID
    level: Literal['image', 'crop']
    decision: Literal['same', 'different']


# --- the gallery kinds (15a section 3.3, phase 5) ----------------------------------------------


def _wire(value: str) -> str:
    to_uuid(value)
    return value


WireId = Annotated[str, AfterValidator(_wire)]
"""A content id as the wire carries it (``image_id``, a face id): 32 lowercase hex digits."""

EntityKind = Literal['person', 'place', 'event', 'trip', 'album', 'keyword', 'memory', 'meaning']
"""``entities.kind`` (the check of ``src.db.models.gallery.ENTITY_KINDS``)."""
AlbumSort = Literal['position', 'taken_asc', 'taken_desc']
MemoryState = Literal['suggested', 'saved', 'dismissed']


class FlagSet(Payload):
    """``favourite_set``, ``hidden_set``, ``archived_set``, ``locked_set``."""

    value: bool


class PickSet(Payload):
    value: Literal['pick', 'reject', 'none']


class CaptureCorrected(Payload):
    """A person's correction of a photo's time or position. A field left ``None`` is not corrected
    by this claim: the time (``taken_local`` with ``offset_minutes``) and the position (``lat`` with
    ``lon``) each take the newest live claim that sets them. ``altitude_m`` rides with a position
    and is kept in the record only: ``photo_state`` holds no altitude."""

    taken_local: dt.datetime | None = None
    offset_minutes: int | None = Field(default=None, ge=-12 * 60, le=14 * 60)
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    altitude_m: float | None = None
    place_held: bool = False
    """A person's position that stands in the photo's capture row and not here (a copy into a project):
    a claim is never changed, so coordinates in it would outlive a later location policy."""
    location_source: Literal['user', 'gpx', 'track']
    """Where the corrected position came from (a position read from the file is ``exif``)."""

    @model_validator(mode='after')
    def _one_correction(self) -> Self:
        if (self.lat is None) != (self.lon is None):
            msg = 'a corrected position names both lat and lon'
            raise ValueError(msg)
        if self.taken_local is not None and self.taken_local.tzinfo is not None:
            msg = 'taken_local is the wall clock of the photo: no time zone'
            raise ValueError(msg)
        if self.offset_minutes is not None and self.taken_local is None:
            msg = 'an offset corrects a time: name taken_local with it'
            raise ValueError(msg)
        if self.altitude_m is not None and self.lat is None:
            msg = 'an altitude rides with a position: name lat and lon with it'
            raise ValueError(msg)
        if self.place_held and self.lat is not None:
            msg = 'a correction names the position or says the capture row holds it'
            raise ValueError(msg)
        if (self.taken_local, self.lat) == (None, None) and not self.place_held:
            msg = 'a correction sets a time or a position'
            raise ValueError(msg)
        return self


class TextSet(Payload):
    """A person's title or caption. ``None`` leaves the field to an older claim or the file; an
    empty string clears it."""

    title: str | None = None
    caption: str | None = None

    @model_validator(mode='after')
    def _sets_something(self) -> Self:
        if self.title is None and self.caption is None:
            msg = 'a text claim sets a title or a caption'
            raise ValueError(msg)
        return self


class EntityCreated(Payload):
    kind: EntityKind
    name: str | None = None


class EntityNamed(Payload):
    name: str = Field(min_length=1)
    parent_entity_id: uuid.UUID | None = None
    """The parent keyword (a keyword's hierarchy); ``None`` is the top level."""


class EntityMerged(Payload):
    into_entity_id: uuid.UUID


class EntityHidden(Payload):
    hidden: bool


class EntityDescribed(Payload):
    """An album's description; an empty string clears it."""

    description: str


class EntityCoverSet(Payload):
    """The cover photo; the claim row carries its ``photo_key`` too, so erasing the photo deletes
    the claim."""

    photo_id: WireId


class EntitySortSet(Payload):
    sort: AlbumSort


class EntityNoteSet(Payload):
    """A person's note on an event, trip or memory; ``None`` clears it. The text is trimmed and holds 1 to
    :data:`NOTE_MAX_CHARS` characters."""

    note: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=NOTE_MAX_CHARS)
        ]
        | None
    )


class PersonBirthDateSet(Payload):
    """A person's birth date, with or without the year; all three ``None`` clears it. A day needs its month
    (and the month its day), a year needs both, and the month has the day (29 February is allowed)."""

    month: int | None = Field(default=None, ge=1, le=12)
    day: int | None = Field(default=None, ge=1, le=31)
    year: int | None = Field(default=None, ge=BIRTH_YEAR_MIN, le=BIRTH_YEAR_MAX)

    @model_validator(mode='after')
    def _a_whole_date(self) -> Self:
        if (self.month is None) != (self.day is None):
            msg = 'give month and day together or neither'
            raise ValueError(msg)
        if self.month is None:
            if self.year is not None:
                msg = 'a year needs its month and day'
                raise ValueError(msg)
            return self
        if self.day is not None and self.day > calendar.monthrange(2000, self.month)[1]:
            msg = f'month {self.month} has no day {self.day}'
            raise ValueError(msg)
        return self


class PersonPinnedSet(Payload):
    """A person pins a person to the top of the people list, or lets it go (``pinned`` false)."""

    pinned: bool


class VideoTrimSet(Payload):
    """The span of a video a person keeps (``photo_state.trim``); the original is never changed. Taking the
    trim off is a withdraw of the claim, so the older span comes back."""

    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)

    @model_validator(mode='after')
    def _span(self) -> Self:
        if self.end_s <= self.start_s:
            msg = 'a trim ends after it starts'
            raise ValueError(msg)
        return self


class MemberChange(Payload):
    """``member_added``, ``member_removed``: the member photo, also on the row as ``photo_key``."""

    subject_kind: Literal['photo']
    subject_id: WireId
    position: float | None = None


class FaceDecision(Payload):
    """``face_confirmed``, ``face_rejected``: the person the face is or is not."""

    person_entity_id: uuid.UUID


class ExclusionDecision(Payload):
    """``exclusion_forced``, ``exclusion_released``: the rule's wire id; the fold turns it into the
    rule's key with one set read, and a claim of a deleted rule is ignored."""

    rule_id: uuid.UUID


class StackPickSet(Payload):
    """The stack a photo is the chosen top of: the stack's ``lineage_id``, the id the wire serves as
    ``group_id``. ``None`` says the photo is no stack's top any more: a pick of another photo of the
    stack writes it on the photo it replaces, so the newest live claim of each photo decides and
    withdrawing the newer claim brings the older one back."""

    group_id: uuid.UUID | None


class MemoryStateSet(Payload):
    state: MemoryState


class MemoryReadySet(Payload):
    """A person's "Finish now" on a memory: it is ready at once. It folds into nothing
    (``memory_details.ready_at`` is written beside it); it is the record that the person decided."""


class MemoryTimelineSet(Payload):
    """A person's edited timeline of a memory; the body model is the timeline lane's."""

    timeline: dict[str, Any]


def _box_state(value: str) -> str:
    if value not in BOX_STATES:
        msg = f'box state {value!r} is not one of {BOX_STATES}'
        raise ValueError(msg)
    return value


PAYLOAD_MODELS: dict[ClaimKind, type[Payload]] = {
    ClaimKind.ITEM_DRAWN: ItemDrawn,
    ClaimKind.GEOMETRY_SET: GeometrySet,
    ClaimKind.CLASS_SET: ClassSet,
    ClaimKind.CLASS_CLEARED: ClassCleared,
    ClaimKind.CLASS_MOVED: ClassMoved,
    ClaimKind.HOLDOUT_FROZEN: HoldoutFrozen,
    ClaimKind.EXCLUDED: Excluded,
    ClaimKind.RESTORED: Empty,
    ClaimKind.REVIEW_DISMISSED: Empty,
    ClaimKind.REVIEW_RESTORED: Empty,
    ClaimKind.VLM_DISMISSED: VlmDismissed,
    ClaimKind.PROBE_DISMISSED: ProbeDismissed,
    ClaimKind.NEEDS_NEW_CLASS: NeedsNewClass,
    ClaimKind.AUDIT_SAMPLED: AuditSampled,
    ClaimKind.COMBINE_CONFLICT: CombineConflict,
    ClaimKind.REGION_STATUS_SET: RegionStatusSet,
    ClaimKind.BOX_CREATED: BoxCreated,
    ClaimKind.BOX_MOVED: BoxMoved,
    ClaimKind.BOX_STATE_SET: BoxStateSet,
    ClaimKind.BOX_TEXT_SET: BoxTextSet,
    ClaimKind.BOX_DELETED: BoxDeleted,
    ClaimKind.DUPLICATE_VERDICT: DuplicateVerdict,
    ClaimKind.WITHDRAW: Empty,
    ClaimKind.FAVOURITE_SET: FlagSet,
    ClaimKind.HIDDEN_SET: FlagSet,
    ClaimKind.ARCHIVED_SET: FlagSet,
    ClaimKind.LOCKED_SET: FlagSet,
    ClaimKind.PICK_SET: PickSet,
    ClaimKind.TRASHED: Empty,
    ClaimKind.UNTRASHED: Empty,
    ClaimKind.CAPTURE_CORRECTED: CaptureCorrected,
    ClaimKind.TEXT_SET: TextSet,
    ClaimKind.ENTITY_CREATED: EntityCreated,
    ClaimKind.ENTITY_NAMED: EntityNamed,
    ClaimKind.ENTITY_MERGED: EntityMerged,
    ClaimKind.ENTITY_HIDDEN: EntityHidden,
    ClaimKind.ENTITY_DESCRIBED: EntityDescribed,
    ClaimKind.ENTITY_COVER_SET: EntityCoverSet,
    ClaimKind.ENTITY_SORT_SET: EntitySortSet,
    ClaimKind.MEMBER_ADDED: MemberChange,
    ClaimKind.MEMBER_REMOVED: MemberChange,
    ClaimKind.FACE_CONFIRMED: FaceDecision,
    ClaimKind.FACE_REJECTED: FaceDecision,
    ClaimKind.EXCLUSION_FORCED: ExclusionDecision,
    ClaimKind.EXCLUSION_RELEASED: ExclusionDecision,
    ClaimKind.STACK_PICK_SET: StackPickSet,
    ClaimKind.MEMORY_STATE_SET: MemoryStateSet,
    ClaimKind.MEMORY_TIMELINE_SET: MemoryTimelineSet,
    ClaimKind.ENTITY_NOTE_SET: EntityNoteSet,
    ClaimKind.PERSON_BIRTH_DATE_SET: PersonBirthDateSet,
    ClaimKind.MEMORY_READY_SET: MemoryReadySet,
    ClaimKind.PERSON_PINNED_SET: PersonPinnedSet,
    ClaimKind.VIDEO_TRIM: VideoTrimSet,
}


class PayloadError(ValueError):
    """A payload that does not fit its kind (the row is never written)."""


def parse_payload(kind: ClaimKind, data: dict[str, Any]) -> Payload:
    """The typed payload of ``kind`` from its stored JSON, or :class:`PayloadError`."""
    try:
        return PAYLOAD_MODELS[kind].model_validate(data)
    except ValidationError as exc:
        msg = f'{kind.value}: {exc}'
        raise PayloadError(msg) from exc


def payload_json(payload: Payload) -> dict[str, Any]:
    """The JSON object stored in ``claims.payload``."""
    return payload.model_dump(mode='json', exclude_none=False)
