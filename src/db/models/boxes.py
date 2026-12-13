"""Machine boxes of the region stage, their text readings and OCR lines (15a section 2.3)."""

import datetime as dt
import uuid

from sqlalchemy import (
    BigInteger,
    ForeignKey,
    Identity,
    Index,
    Integer,
    SmallInteger,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.storage_common import RealArray, bbox_check, fk_index, project_column
from src.db.search_config import SEARCH_CONFIG
from src.db.types import NOW, check, in_list
from src.domain.region_boxes import BOX_STATES


READERS = ('ocr', 'vlm', 'vote', 'line_reader')
TEXT_TIERS = ('confident', 'partial', 'none')


class RegionBox(Base):
    """A machine box of the region stage, or an import's proposed box."""

    __tablename__ = 'region_boxes'
    __table_args__ = (
        UniqueConstraint('item_key', 'box_id', name='uq_region_boxes_item_box'),
        fk_index('region_boxes', 'project_id'),
        fk_index('region_boxes', 'import_id', partial=True),
        check('bbox', bbox_check('bbox')),
        check('state', in_list('state', tuple(BOX_STATES))),
    )

    box_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    item_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='CASCADE')
    )
    box_id: Mapped[str]
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    region_seq: Mapped[int] = mapped_column(Integer)
    bbox: Mapped[list[float]] = mapped_column(RealArray)
    state: Mapped[str]
    score: Mapped[float | None] = mapped_column(REAL)
    detector: Mapped[str | None]
    detector_version: Mapped[str | None]
    source: Mapped[str | None]
    confidence: Mapped[str | None]
    rejection_reason: Mapped[str | None]
    detected_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    import_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('dataset_imports.id', ondelete='CASCADE')
    )
    # The Laplacian variance and the dark and bright shares of the box (revision 0087).
    sharpness: Mapped[float | None] = mapped_column(REAL)
    exposure_dark: Mapped[float | None] = mapped_column(REAL)
    exposure_bright: Mapped[float | None] = mapped_column(REAL)


class BoxText(Base):
    """One reading per box and reader; a vote over the frames of one vehicle is one row per member
    box with reader ``vote``.

    ``ix_box_texts_vote`` serves the members of one vote; ``ix_box_texts_readings`` the highest
    ``box_key`` of a project's readings (the vote sweep's watermark)."""

    __tablename__ = 'box_texts'
    __table_args__ = (
        fk_index('box_texts', 'project_id'),
        Index(
            'ix_box_texts_vote',
            'project_id',
            'vote_id',
            postgresql_where=text('vote_id IS NOT NULL'),
        ),
        Index(
            'ix_box_texts_readings',
            'project_id',
            'box_key',
            postgresql_where=text("reader <> 'vote'"),
        ),
        check('reader', in_list('reader', READERS)),
        check('tier', 'tier IS NULL OR ' + in_list('tier', TEXT_TIERS)),
    )

    box_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('region_boxes.box_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    reader: Mapped[str] = mapped_column(primary_key=True)
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    text: Mapped[str | None]
    text_raw: Mapped[str | None]
    text_frame: Mapped[str | None]
    invalid: Mapped[str | None]
    confidence: Mapped[float | None] = mapped_column(REAL)
    conf_char_min: Mapped[float | None] = mapped_column(REAL)
    jurisdiction: Mapped[str | None]
    jurisdiction_conf: Mapped[float | None] = mapped_column(REAL)
    tier: Mapped[str | None]
    run_id: Mapped[uuid.UUID | None]
    vote_id: Mapped[uuid.UUID | None]
    n_frames: Mapped[int | None] = mapped_column(SmallInteger)
    n_agree: Mapped[int | None] = mapped_column(SmallInteger)


class TextLine(Base):
    """An OCR line: whole photo (``item_key`` NULL) or item crop."""

    __tablename__ = 'text_lines'
    __table_args__ = (
        fk_index('text_lines', 'project_id'),
        fk_index('text_lines', 'photo_key'),
        fk_index('text_lines', 'item_key', partial=True),
        # V5: the lines of a video moment, and the cascade of a deleted video frame (chapter 14)
        fk_index('text_lines', 'video_frame_key', partial=True),
    )

    line_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    item_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='CASCADE')
    )
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    seq: Mapped[int] = mapped_column(SmallInteger)
    text: Mapped[str]
    text_raw: Mapped[str | None]
    box_norm: Mapped[list[float]] = mapped_column(RealArray)
    polygon: Mapped[list[float] | None] = mapped_column(RealArray)
    det_score: Mapped[float | None] = mapped_column(REAL)
    rec_score: Mapped[float | None] = mapped_column(REAL)
    rel_height: Mapped[float | None] = mapped_column(REAL)
    language: Mapped[str | None]
    video_frame_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('video_frames.video_frame_key', ondelete='CASCADE')
    )
    """The sampled frame of a video the line was read from; ``NULL`` for the line of a still photo."""


# V26: the words read in a video frame, under the project (read through ``op_video_frames_matching``)
Index(
    'ix_text_lines_video_words',
    TextLine.project_id,
    text(f"to_tsvector('{SEARCH_CONFIG}', text)"),
    postgresql_using='gin',
    postgresql_where=TextLine.video_frame_key.is_not(None),
)
