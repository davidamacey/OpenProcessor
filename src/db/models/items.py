"""Item identity and the machine results about an item (15a section 2.3).

``items`` never changes in meaning and is never emptied; every result table below it can be emptied
and filled again by a re-run. A row with ``op_id`` or ``import_id`` set is not rebuildable (R2).
"""

import datetime as dt
import uuid
from typing import Any, get_args

from sqlalchemy import (
    BigInteger,
    ForeignKey,
    Identity,
    Index,
    Integer,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.storage_common import RealArray, bbox_check, fk_index, project_column
from src.db.types import EMPTY_ARRAY, NOW, check, in_list
from src.domain.results import OpinionOutcome, OpinionSource


OPINION_SOURCES = get_args(OpinionSource)
OPINION_OUTCOMES = get_args(OpinionOutcome)
NOTE_KINDS = ('proposal', 'class_mismatch', 'missed_label', 'unmatched_detection')
GAP_REASONS = ('not_selected', 'failed')


class Item(Base):
    __tablename__ = 'items'
    __table_args__ = (
        UniqueConstraint('project_id', 'crop_id', name='uq_items_crop_id'),
        fk_index('items', 'photo_key'),
    )

    item_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    crop_id: Mapped[uuid.UUID]
    box_seq: Mapped[int] = mapped_column(Integer, server_default='0')
    geometry_seq: Mapped[int] = mapped_column(Integer, server_default='0')
    region_seq: Mapped[int] = mapped_column(Integer, server_default='0')
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    # copies of item_state.area and rank, written by store_states only when they change (15a 2.3)
    sort_area: Mapped[float] = mapped_column(REAL, server_default='0')
    sort_rank: Mapped[int] = mapped_column(SmallInteger, server_default='0')


Index('ix_items_created', Item.project_id, Item.created_at.desc(), Item.crop_id.desc())
Index('ix_items_sort_area', Item.project_id, Item.sort_area, Item.crop_id)
Index('ix_items_sort_rank', Item.project_id, Item.sort_rank, Item.crop_id)


class Detection(Base):
    __tablename__ = 'detections'
    __table_args__ = (
        UniqueConstraint('item_key', 'analyser_id', name='uq_detections_item_analyser'),
        fk_index('detections', 'project_id'),
        fk_index('detections', 'photo_key'),
        fk_index('detections', 'import_id', partial=True),
        check('bbox', bbox_check('bbox')),
        check('keypoints', 'keypoints IS NULL OR cardinality(keypoints) % 3 = 0'),
        check('obb', 'obb IS NULL OR cardinality(obb) = 8'),
    )

    detection_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    item_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='CASCADE')
    )
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    bbox: Mapped[list[float]] = mapped_column(RealArray)
    class_name: Mapped[str | None]
    class_id: Mapped[int | None] = mapped_column(Integer)
    confidence: Mapped[float | None] = mapped_column(REAL)
    proposal_name: Mapped[str | None]
    blur_lap_var: Mapped[float | None] = mapped_column(REAL)
    blur_lap_ratio: Mapped[float | None] = mapped_column(REAL)
    blur_full_var: Mapped[float | None] = mapped_column(REAL)
    prompt: Mapped[str | None]
    mask_polygon: Mapped[list[float] | None] = mapped_column(RealArray)
    import_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('dataset_imports.id', ondelete='CASCADE')
    )
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    # A pose item's key points: flat ``x, y, visibility`` triples (revision 0078 adds the column last).
    keypoints: Mapped[list[float] | None] = mapped_column(RealArray)
    # The track of the still box this detection was made from (``video_object_tracks``); revision 0079 adds the column.
    track_no: Mapped[int | None] = mapped_column(Integer)
    # The share of the box's pixels at or below the dark cut and at or above the bright cut; revision 0087.
    exposure_dark: Mapped[float | None] = mapped_column(REAL)
    exposure_bright: Mapped[float | None] = mapped_column(REAL)
    # A rotated box's four corners as eight flat ``x, y`` values (revision 0114).
    obb: Mapped[list[float] | None] = mapped_column(RealArray)


Index(
    'ix_detections_confidence',
    Detection.project_id,
    Detection.analyser_id,
    Detection.confidence.desc().nulls_last(),
    Detection.item_key.desc(),
)
Index(
    'ix_detections_blur',
    Detection.project_id,
    Detection.analyser_id,
    Detection.blur_lap_ratio,
    Detection.item_key,
)
Index(
    'ix_detections_exposure',
    Detection.project_id,
    Detection.analyser_id,
    func.greatest(Detection.exposure_dark, Detection.exposure_bright),
    Detection.item_key,
)
Index(
    'ix_detections_sharpness',
    Detection.project_id,
    Detection.analyser_id,
    Detection.blur_lap_var,
    Detection.item_key,
)
Index(
    'ix_detections_class_name',
    Detection.project_id,
    Detection.analyser_id,
    Detection.class_name,
    Detection.item_key,
)


class ClassOpinion(Base):
    """One machine class opinion per item and source."""

    __tablename__ = 'class_opinions'
    __table_args__ = (
        fk_index('class_opinions', 'project_id'),
        fk_index('class_opinions', 'import_id', partial=True),
        check('source', in_list('source', OPINION_SOURCES)),
        check('outcome', in_list('outcome', OPINION_OUTCOMES)),
        check('import_source', "(source = 'import_suggestion') = (import_id IS NOT NULL)"),
        check(
            'operation_source',
            "source NOT IN ('assist_propagated', 'adopted_detector') OR op_id IS NOT NULL",
        ),
    )

    item_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    source: Mapped[str] = mapped_column(primary_key=True)
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    class_name: Mapped[str | None]
    class_id_hint: Mapped[int | None] = mapped_column(Integer)
    outcome: Mapped[str]
    confidence: Mapped[float | None] = mapped_column(REAL)
    confidence_cat: Mapped[str | None]
    raw_label: Mapped[str | None]
    raw_label_conf: Mapped[float | None] = mapped_column(REAL)
    raw_class: Mapped[str | None]
    proposed_class: Mapped[str | None]
    empty_reason: Mapped[str | None]
    via: Mapped[str | None]
    op_id: Mapped[uuid.UUID | None]
    import_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('dataset_imports.id', ondelete='CASCADE')
    )
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


Index(
    'ix_class_opinions_op',
    ClassOpinion.op_id,
    ClassOpinion.item_key,
    postgresql_where=text('op_id IS NOT NULL'),
)
Index(
    'ix_class_opinions_raw_label',
    ClassOpinion.project_id,
    ClassOpinion.raw_label,
    postgresql_where=text('raw_label IS NOT NULL'),
)
Index(
    'ix_class_opinions_proposed',
    ClassOpinion.project_id,
    ClassOpinion.proposed_class,
    postgresql_where=text("outcome = 'new_class_pending'"),
)


class RawLabelCluster(Base):
    """Clustering of VLM raw label strings (today ``vlm_label_cluster_*`` on every item)."""

    __tablename__ = 'raw_label_clusters'

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    raw_label: Mapped[str] = mapped_column(primary_key=True)
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    label_cluster_id: Mapped[int] = mapped_column(Integer)
    cluster_name: Mapped[str]
    distance: Mapped[float | None] = mapped_column(REAL)


class ItemRegionResult(Base):
    """The region stage's item-level outcome; replaced on a re-run."""

    __tablename__ = 'item_region_results'
    __table_args__ = (fk_index('item_region_results', 'project_id'),)

    item_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    status: Mapped[str]
    reason: Mapped[str | None]
    verified: Mapped[bool | None]
    verified_at: Mapped[dt.datetime | None]
    verifier: Mapped[str | None]
    verifier_version: Mapped[str | None]
    auto_confirmed: Mapped[bool | None]
    visible: Mapped[bool | None]
    skip_verify: Mapped[bool | None]
    gate_skip: Mapped[str | None]
    detector_chain: Mapped[list[str]] = mapped_column(ARRAY(Text()), server_default=EMPTY_ARRAY)
    set_complete: Mapped[bool | None]
    detected_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


Index(
    'ix_item_region_results_pending',
    ItemRegionResult.project_id,
    ItemRegionResult.item_key,
    postgresql_where=text("status IN ('pending_detection', 'pending_verification')"),
)
Index(
    'ix_item_region_results_gate_skip',
    ItemRegionResult.project_id,
    ItemRegionResult.item_key,
    postgresql_where=text('gate_skip IS NOT NULL'),
)


class ItemNote(Base):
    """Re-detect and import notes on an item; the wire ``proposal_chain`` is its ``proposal`` rows."""

    __tablename__ = 'item_notes'
    __table_args__ = (
        fk_index('item_notes', 'project_id'),
        fk_index('item_notes', 'item_key'),
        fk_index('item_notes', 'import_id', partial=True),
        check('kind', in_list('kind', NOTE_KINDS)),
    )

    note_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    item_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='CASCADE')
    )
    kind: Mapped[str]
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    import_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('dataset_imports.id', ondelete='CASCADE')
    )
    body: Mapped[Any] = mapped_column(JSONB)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class Face(Base):
    __tablename__ = 'faces'
    __table_args__ = (
        UniqueConstraint('project_id', 'face_id', name='uq_faces_face_id'),
        # revision 0055: a project's faces in key order (the unheld-face count walks them from a mark)
        Index('ix_faces_project_key', 'project_id', 'face_key'),
        fk_index('faces', 'photo_key'),
        fk_index('faces', 'person_item_key', partial=True),
        # the cascade of a deleted video frame (chapter 14): its faces are found by this key
        fk_index('faces', 'video_frame_key', partial=True),
        # V4: the highest track number among a video's faces (``video_frames._TRACK_BASE``)
        Index(
            'ix_faces_video_track',
            'photo_key',
            'track_no',
            postgresql_where=text('track_no IS NOT NULL'),
        ),
        check('landmarks', 'landmarks IS NULL OR cardinality(landmarks) = 10'),
        check('detection_pair', '(landmarks IS NULL) = (det_score IS NULL)'),
        check('track_needs_frame', 'track_no IS NULL OR video_frame_key IS NOT NULL'),
        check('eyes_closed', 'eyes_closed IS NULL OR eyes_closed BETWEEN 0 AND 1'),
        check('smile', 'smile IS NULL OR smile BETWEEN 0 AND 1'),
    )

    face_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    face_id: Mapped[uuid.UUID]
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    person_item_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='SET NULL')
    )
    bbox: Mapped[list[float]] = mapped_column(RealArray)
    """``[x1, y1, x2, y2]`` normalised to the *displayed* frame: the engine applies the photo's EXIF orientation
    (``photos.frame``) before it detects (``engine/crates/frame_engine/src/kernels.rs`` ``orient_source``: a transpose
    for 5 to 8, then a horizontal and a vertical flip), so a box is not in the stored raster's axes."""
    landmarks: Mapped[list[float] | None] = mapped_column(RealArray)
    """The detector's five landmarks; ``NULL`` for a face a person drew or a file named (no detection)."""
    det_score: Mapped[float | None] = mapped_column(REAL)
    """The detector's score; ``NULL`` exactly when ``landmarks`` is (``ck_faces_detection_pair``)."""
    quality: Mapped[float | None] = mapped_column(REAL)
    yaw_deg: Mapped[float | None] = mapped_column(REAL)
    side_px: Mapped[int | None] = mapped_column(Integer)
    sharpness: Mapped[float | None] = mapped_column(REAL)
    video_frame_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('video_frames.video_frame_key', ondelete='CASCADE')
    )
    """The sampled frame of a video a face was found in; ``NULL`` for the face of a still photo."""
    track_no: Mapped[int | None] = mapped_column(Integer)
    """The face track (``video_face_tracks``) the face belongs to; ``NULL`` until the tracks job runs."""
    eyes_closed: Mapped[float | None] = mapped_column(REAL)
    """The lower of the two blink scores, 0 to 1 (closed from ``face_expressions.EYES_CLOSED_CUT``); ``NULL``: not judged."""
    smile: Mapped[float | None] = mapped_column(REAL)
    """The smile score, 0 to 1; ``NULL``: not judged."""


class VectorGap(Base):
    """Why a subject has no vector in a space: the reader's explanation, never a work list."""

    __tablename__ = 'vector_gaps'
    __table_args__ = (
        fk_index('vector_gaps', 'project_id'),
        check('reason', in_list('reason', GAP_REASONS)),
    )

    space_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('embedding_spaces.id', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    subject_key: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    reason: Mapped[str]
