"""What a library keeps about a video as a library item (chapter 14, revision ``0037_library_video``).

A video is one ``photos`` row (``media_kind = 'video'``) with its stream facts in ``library_videos`` by
``photo_key``. These tables hold what the analysis finds in it: the sampled frames, the face tracks, the caption
tracks with their cues, and the highlight. Every table carries ``project_id`` with the forced row-level security
of ``schema_0010`` and goes with its photo (``ON DELETE CASCADE``), so erasing a photo removes them.
"""

import datetime as dt
import uuid

from sqlalchemy import (
    BigInteger,
    Computed,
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
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.boxes import TEXT_TIERS
from src.db.models.storage_common import RealArray, fk_index, project_column
from src.db.search_config import SEARCH_CONFIG
from src.db.types import NOW, check, in_list


CAPTION_SOURCES = ('embedded', 'sidecar', 'speech')
"""Where a caption track came from: a subtitle stream of the file, a ``.srt`` or ``.vtt`` beside it, or speech."""

STILL_BOX_SOURCES = ('object', 'pose', 'open_vocab', 'region')
"""What found the box of a kept still: the video engine's object detector, the pose model, the SAM 3 prompt pass,
or (``region``) a detector looking inside an object's box (the plate on a vehicle)."""


def _photo_key(*, primary_key: bool = False) -> Mapped[int]:
    return mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=primary_key
    )


class VideoFrame(Base):
    """One sampled frame of a video: its time, its segment and the signals the analysis measured."""

    __tablename__ = 'video_frames'
    __table_args__ = (
        # V3: a video's frames in time order, the moment read
        UniqueConstraint('photo_key', 't_s', name='uq_video_frames_time'),
        fk_index('video_frames', 'project_id'),
    )

    video_frame_key: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = _photo_key()
    t_s: Mapped[float] = mapped_column(REAL)
    """The presentation time of the frame, in seconds from the start of the video."""
    segment_no: Mapped[int] = mapped_column(Integer)
    """The scene segment (a shot) the frame is in; a face track never spans two segments."""
    quality: Mapped[float | None] = mapped_column(REAL)
    motion: Mapped[float | None] = mapped_column(REAL)
    faces: Mapped[int] = mapped_column(SmallInteger, server_default=text('0'))
    has_text: Mapped[bool] = mapped_column(server_default=text('false'))
    still_key: Mapped[str | None]
    """The derived key of the kept still of the frame (a face tile is cut from it); ``NULL``: not kept."""
    still_sha256: Mapped[str | None]
    """The SHA-256 (lower-case hex) of the kept still's bytes: what its landing in a labeling project is checked
    against (revision 0077 adds the column last); ``NULL`` for a still kept before it, and for a frame with none."""


class VideoStillBox(Base):
    """One box found in a kept still of a video. A send to a labeling project makes one item of each."""

    __tablename__ = 'video_still_boxes'
    __table_args__ = (
        UniqueConstraint(
            'video_frame_key', 'source', 'ordinal', name='uq_video_still_boxes_frame_source'
        ),
        # the cascade of a deleted video, and the stills of a video in frame order
        Index('ix_video_still_boxes_photo_frame', 'photo_key', 'video_frame_key'),
        fk_index('video_still_boxes', 'project_id'),
        check('source', in_list('source', STILL_BOX_SOURCES)),
        check('box', 'cardinality(box) = 4'),
        check('keypoints', 'keypoints IS NULL OR cardinality(keypoints) % 3 = 0'),
        check('mask_polygon', 'mask_polygon IS NULL OR cardinality(mask_polygon) % 2 = 0'),
        # a region box has its object's box as parent and only a region box has one; only a region box is read
        check('parent', "(source = 'region') = (parent_still_box_key IS NOT NULL)"),
        check('text_owner', "text IS NULL OR source = 'region'"),
        check('text_pair', '(text IS NULL) = (text_fold IS NULL)'),
        check('text_tier', 'text_tier IS NULL OR ' + in_list('text_tier', TEXT_TIERS)),
    )

    still_box_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = _photo_key()
    video_frame_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('video_frames.video_frame_key', ondelete='CASCADE')
    )
    source: Mapped[str]
    ordinal: Mapped[int] = mapped_column(SmallInteger)
    """The box's place among the boxes of its source in the still's answer."""
    track_no: Mapped[int | None] = mapped_column(Integer)
    """The ``video_object_tracks`` number of the box's track; ``NULL``: no track."""
    class_name: Mapped[str]
    """The class as the project's registry spells it (the identity of a class is its name)."""
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    box: Mapped[list[float]] = mapped_column(RealArray)
    """``[x1, y1, x2, y2]`` normalised to the displayed frame."""
    score: Mapped[float] = mapped_column(REAL)
    keypoints: Mapped[list[float] | None] = mapped_column(RealArray)
    """A pose box's key points: flat ``x, y, visibility`` triples in the model's order."""
    mask_polygon: Mapped[list[float] | None] = mapped_column(RealArray)
    """A prompt hit's mask outline: flat ``x, y`` pairs."""
    parent_still_box_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('video_still_boxes.still_box_key', ondelete='CASCADE')
    )
    """The object's box a ``region`` box was found in; ``NULL`` for every other source. Deleting the object's box
    deletes its regions and their readings."""
    text: Mapped[str | None]
    """The folded reading of a ``region`` box, as ``box_state`` folds a photo's (the two-reader rule over
    ``still_box_texts``)."""
    text_fold: Mapped[str | None]
    text_tier: Mapped[str | None]
    text_choice: Mapped[str | None]
    text_disagreement: Mapped[bool | None]
    text_reader: Mapped[str | None]
    text_conf_char_min: Mapped[float | None] = mapped_column(REAL)
    text_key: Mapped[str | None] = mapped_column(
        Computed('txt.lookalike_key(text_fold)', persisted=True)
    )
    """The look-alike search key of ``text_fold``, written by the database."""
    text_del_keys: Mapped[list[str] | None] = mapped_column(
        ARRAY(Text), Computed('txt.deletion_keys(txt.lookalike_key(text_fold), 2)', persisted=True)
    )
    """The two-edit deletion keys of ``text_key``, written by the database (a generated column cannot read another
    one, so the key expression is repeated)."""


# plan 15 section 4.3: a plate's reading and the search keys of it, each for a named query
Index(
    'ix_video_still_boxes_parent',
    VideoStillBox.parent_still_box_key,
    postgresql_where=VideoStillBox.parent_still_box_key.is_not(None),
)
Index(
    'ix_video_still_boxes_text',
    VideoStillBox.project_id,
    VideoStillBox.text_fold,
    postgresql_where=VideoStillBox.text_fold.is_not(None),
)
Index(
    'ix_video_still_boxes_key',
    VideoStillBox.project_id,
    VideoStillBox.text_key,
    postgresql_where=VideoStillBox.text_key.is_not(None),
)
Index(
    'ix_video_still_boxes_key_trgm',
    VideoStillBox.project_id,
    VideoStillBox.text_key,
    postgresql_using='gin',
    postgresql_ops={'text_key': 'gin_trgm_ops'},
    postgresql_where=VideoStillBox.text_key.is_not(None),
)
Index(
    'ix_video_still_boxes_del_keys',
    VideoStillBox.project_id,
    VideoStillBox.text_del_keys,
    postgresql_using='gin',
    postgresql_where=VideoStillBox.text_key.is_not(None),
)


STILL_BOX_READERS = ('ocr', 'line_reader')
"""The readers of a still box's text: the engine's recogniser and the plate line reader."""


class StillBoxText(Base):
    """One reading per still box and reader, general like ``box_texts`` (the readings of a ``region`` box today)."""

    __tablename__ = 'still_box_texts'
    __table_args__ = (
        fk_index('still_box_texts', 'project_id'),
        # retention: the readings older than the policy's days
        Index('ix_still_box_texts_read', 'project_id', 'read_at'),
        check('reader', in_list('reader', STILL_BOX_READERS)),
        check('tier', 'tier IS NULL OR ' + in_list('tier', TEXT_TIERS)),
    )

    still_box_key: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey('video_still_boxes.still_box_key', ondelete='CASCADE'),
        primary_key=True,
    )
    reader: Mapped[str] = mapped_column(primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    text: Mapped[str | None]
    text_raw: Mapped[str | None]
    confidence: Mapped[float | None] = mapped_column(REAL)
    conf_char_min: Mapped[float | None] = mapped_column(REAL)
    tier: Mapped[str | None]
    read_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    """When the reading was made: what retention ages out."""


class VideoFaceTrack(Base):
    """One face followed through consecutive samples of a segment; its exemplar is the face the grouping sees."""

    __tablename__ = 'video_face_tracks'
    __table_args__ = (
        # V7: from a person's face to its video span
        Index('ix_video_face_tracks_exemplar', 'exemplar_face_key'),
        fk_index('video_face_tracks', 'project_id'),
    )

    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = _photo_key(primary_key=True)
    track_no: Mapped[int] = mapped_column(Integer, primary_key=True)
    start_s: Mapped[float] = mapped_column(REAL)
    end_s: Mapped[float] = mapped_column(REAL)
    exemplar_face_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('faces.face_key', ondelete='CASCADE')
    )
    n_faces: Mapped[int] = mapped_column(Integer)


class VideoObjectTrack(Base):
    """One object followed through a video by the video engine's tracker: its class name (the identity of a
    class is its name), its span and the best box it had."""

    __tablename__ = 'video_object_tracks'
    __table_args__ = (
        check('best_box', 'cardinality(best_box) = 4'),
        check('start_position', '(start_lat IS NULL) = (start_lon IS NULL)'),
        check('end_position', '(end_lat IS NULL) = (end_lon IS NULL)'),
        check('best_position', '(best_lat IS NULL) = (best_lon IS NULL)'),
        check('path_m', 'path_m IS NULL OR path_m >= 0'),
        check('sample_boxes', 'sample_boxes IS NULL OR cardinality(sample_boxes) % 5 = 0'),
    )

    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = _photo_key(primary_key=True)
    track_no: Mapped[int] = mapped_column(Integer, primary_key=True)
    class_name: Mapped[str]
    start_s: Mapped[float] = mapped_column(REAL)
    end_s: Mapped[float] = mapped_column(REAL)
    best_t_s: Mapped[float] = mapped_column(REAL)
    best_box: Mapped[list[float]] = mapped_column(RealArray)
    """``[x1, y1, x2, y2]`` normalised to the displayed frame, at ``best_t_s``."""
    score: Mapped[float] = mapped_column(REAL)
    n_frames: Mapped[int] = mapped_column(Integer)
    track_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True))
    """The track's integer key (revision 0078): the ``subject_key`` of its vector in a ``video_track`` space. Never
    written: a track written again keeps it."""
    start_utc: Mapped[dt.datetime | None]
    end_utc: Mapped[dt.datetime | None]
    """When the track started and ended on the clock; ``NULL`` when the video has no clock."""
    start_lat: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    start_lon: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    end_lat: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    end_lon: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    best_lat: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    best_lon: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    """Where the camera was at the start, the end and the best moment; ``NULL`` with no position."""
    path_m: Mapped[float | None] = mapped_column(REAL)
    """The distance the camera travelled while the track lasted."""
    sample_boxes: Mapped[list[float] | None] = mapped_column(RealArray)
    """Flat ``t_s, x1, y1, x2, y2`` for every sampled still where the track had a box, in time order."""
    best_still_box_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('video_still_boxes.still_box_key', ondelete='SET NULL')
    )
    """The object's box on the kept still that is read for plates."""


# Q6: the tracks seen in a window of time; Q5: the tracks near a place; the SET NULL of a deleted still box
Index(
    'ix_video_object_tracks_seen',
    VideoObjectTrack.project_id,
    VideoObjectTrack.start_utc,
    VideoObjectTrack.photo_key,
    VideoObjectTrack.track_no,
    postgresql_where=VideoObjectTrack.start_utc.is_not(None),
)
Index(
    'ix_video_object_tracks_place',
    func.point(VideoObjectTrack.best_lon, VideoObjectTrack.best_lat),
    postgresql_using='gist',
    postgresql_where=VideoObjectTrack.best_lat.is_not(None),
)
Index(
    'ix_video_object_tracks_best',
    VideoObjectTrack.best_still_box_key,
    postgresql_where=VideoObjectTrack.best_still_box_key.is_not(None),
)
# V18: the videos with a class, newest first by ``photo_key``, under the project
Index(
    'ix_video_object_tracks_class',
    VideoObjectTrack.project_id,
    VideoObjectTrack.class_name,
    VideoObjectTrack.photo_key.desc(),
)
# A track by its key (the join of a vector row and of a search hit to its track)
Index('uq_video_object_tracks_key', VideoObjectTrack.track_key, unique=True)


class VideoCaption(Base):
    """A caption track of a video: where it came from, its language and the derived WebVTT file."""

    __tablename__ = 'video_captions'
    __table_args__ = (
        # V8: a video's caption tracks (one per source and language; a track with no language is one too)
        Index(
            'uq_video_captions_track',
            'photo_key',
            'source',
            'language',
            unique=True,
            postgresql_nulls_not_distinct=True,
        ),
        fk_index('video_captions', 'project_id'),
        # V38: the transcripts of a project in key order, for the sweep that reads them again
        Index(
            'ix_video_captions_speech',
            'project_id',
            'caption_key',
            postgresql_where=text("source = 'speech'"),
        ),
        check('source', in_list('source', CAPTION_SOURCES)),
    )

    caption_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = _photo_key()
    source: Mapped[str]
    language: Mapped[str | None]
    label: Mapped[str]
    vtt_key: Mapped[str]
    """The derived store key of the WebVTT file served for the track."""
    cue_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    external_ref: Mapped[str | None]
    """The id of the transcript in OpenTranscribe (a ``speech`` track); ``NULL`` for the other sources."""


class VideoCaptionText(Base):
    """One cue of a caption track, with its words folded for search."""

    __tablename__ = 'video_caption_text'
    __table_args__ = (
        # V9: words said or shown in captions, under the project (read through ``op_video_cues_matching``)
        Index('ix_video_caption_text_words', 'project_id', 'text_fold', postgresql_using='gin'),
        fk_index('video_caption_text', 'project_id'),
    )

    caption_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('video_captions.caption_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    start_s: Mapped[float] = mapped_column(REAL)
    end_s: Mapped[float] = mapped_column(REAL)
    text: Mapped[str] = mapped_column(Text())
    text_fold: Mapped[str] = mapped_column(
        TSVECTOR, Computed(f"to_tsvector('{SEARCH_CONFIG}', text)", persisted=True)
    )
    speaker: Mapped[str | None]
    """Who said the cue (OpenTranscribe's resolved name, else its label); ``NULL`` for a subtitle."""


class VideoHighlight(Base):
    """The one span of 3 to 15 seconds chosen as a video's highlight."""

    __tablename__ = 'video_highlights'
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = _photo_key(primary_key=True)
    start_s: Mapped[float] = mapped_column(REAL)
    end_s: Mapped[float] = mapped_column(REAL)
    score: Mapped[float] = mapped_column(REAL)
    reasons: Mapped[list[str]] = mapped_column(ARRAY(Text()))
    method: Mapped[str]
    computed_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


# V11: the best clips of a period, joined to ``photo_state`` by key set
Index(
    'ix_video_highlights_score',
    VideoHighlight.project_id,
    VideoHighlight.score.desc(),
    VideoHighlight.photo_key.desc(),
)
