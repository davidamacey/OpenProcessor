"""The tables only a library project fills (chapter 4): smart albums, videos, tracks, places, the month counts and the word-search copy.

Created by ``0019_library``. Inside, rows join by their integer key; a ``uuid`` column is the wire id of
a row addressed from outside and is unique with the project. ``geo_places`` is shared reference data
(no project, no row-level security), written only by the place loader.
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    CHAR,
    BigInteger,
    Date,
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
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION, JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.gallery import FILE_ROLES
from src.db.models.photos import SOURCE_STATES
from src.db.models.storage_common import fk_index, project_column
from src.db.types import NOW, UUIDV7, Polygon, check, in_list


SMART_ALBUM_KINDS = ('smart_album', 'saved_search', 'calendar_album')
SMART_ALBUM_STATES = ('suggested', 'saved', 'dismissed')
SMART_ALBUM_MODES = ('sync', 'add_only')
TRACK_SOURCE_KINDS = ('video_embedded', 'gpx_file', 'gpx_upload')
TRACK_POLICIES = ('store', 'store_coarse')
VIDEO_TRANSFERS = ('sdr', 'hlg', 'pq')
VIDEO_ROTATIONS = (0, 90, 180, 270)
PLAYABLE_MODES = ('remux', 'transcode', 'preview', 'clip', 'analysis')
PLAYABLE_STATES = ('preparing', 'ready', 'failed')
PLAYABLE_FAILURES = (
    'source_unreadable', 'unsupported_input', 'out_of_space', 'timeout', 'encoder_unavailable',
    'cancelled', 'job_lost', 'store_unavailable',
)  # fmt: skip


class SumTimeline(Base):
    """Photos per month and visibility (``sum_deltas`` kind 11): a base row written only by the compactor."""

    __tablename__ = 'sum_timeline'
    __table_args__ = {
        'postgresql_with': {
            'fillfactor': 50,
            'autovacuum_vacuum_scale_factor': 0,
            'autovacuum_vacuum_threshold': 2000,
        }
    }

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    bucket: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    vis: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    n: Mapped[int] = mapped_column(BigInteger)


class PhotoSearch(Base):
    """The word-search copy of one photo: title, caption, keyword names and whole-photo text."""

    __tablename__ = 'photo_search'
    __table_args__ = (fk_index('photo_search', 'project_id'),)

    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    doc: Mapped[Any] = mapped_column(TSVECTOR)


# the word searches name the project and match ``doc``: one GIN scan answers both (btree_gin: uuid)
Index('ix_photo_search_doc', PhotoSearch.project_id, PhotoSearch.doc, postgresql_using='gin')


class SmartAlbum(Base):
    """A saved rule over the library. A calendar album (kind ``calendar_album``) is made from a
    calendar entry: ``uq_smart_albums_calendar_event`` is the idempotent upsert of an entry's album (K1)
    and ``ix_smart_albums_state`` serves the suggestions list and its cap (K2)."""

    __tablename__ = 'smart_albums'
    __table_args__ = (
        UniqueConstraint('project_id', 'smart_album_id', name='uq_smart_albums_smart_album_id'),
        Index(
            'uq_smart_albums_calendar_event',
            'project_id',
            'calendar_event_key',
            unique=True,
            postgresql_where=text('calendar_event_key IS NOT NULL'),
        ),
        Index('ix_smart_albums_state', 'project_id', 'state', text('smart_album_key DESC')),
        fk_index('smart_albums', 'calendar_event_key', partial=True),
        check('kind', in_list('kind', SMART_ALBUM_KINDS)),
        check('state', in_list('state', SMART_ALBUM_STATES)),
        check('mode', in_list('mode', SMART_ALBUM_MODES)),
    )

    smart_album_key: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    smart_album_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    title: Mapped[str]
    kind: Mapped[str]
    rule: Mapped[Any] = mapped_column(JSONB)
    rule_version: Mapped[int] = mapped_column(Integer)
    pinned: Mapped[bool] = mapped_column(server_default=text('false'))
    revision: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    state: Mapped[str] = mapped_column(server_default=text("'saved'"))
    mode: Mapped[str] = mapped_column(server_default=text("'sync'"))
    calendar_event_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('calendar_events.calendar_event_key', ondelete='SET NULL')
    )


class VideoFactColumns:
    """The stream facts of one video file, shared by ``library_videos`` and ``motion_clips`` (a Live photo's clip),
    so the two tables cannot name or type a fact differently (SQLAlchemy 2.0, "Composing Mapped Hierarchies with
    Mixins")."""

    size_bytes: Mapped[int] = mapped_column(BigInteger)
    duration_s: Mapped[float | None] = mapped_column(REAL)
    codec: Mapped[str | None]
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    container: Mapped[str | None]
    codec_string: Mapped[str | None]
    audio_codec: Mapped[str | None]
    bit_depth: Mapped[int | None] = mapped_column(SmallInteger)
    transfer: Mapped[str | None]
    frame_rate: Mapped[float | None] = mapped_column(REAL)
    rotation_deg: Mapped[int | None] = mapped_column(SmallInteger)


class LibraryVideo(VideoFactColumns, Base):
    """The stream and analysis facts of a video, joined to its ``photos`` row by ``photo_key``: the wire id is
    the photo's ``image_id`` and the trash is the photo's ``photo_state.trashed_at``."""

    __tablename__ = 'library_videos'
    __table_args__ = (
        UniqueConstraint('project_id', 'content_key', name='uq_library_videos_content_key'),
        # V2 (chapter 14): a photo's video facts by its key
        UniqueConstraint('photo_key', name='uq_library_videos_photo'),
        check('source_state', in_list('source_state', SOURCE_STATES)),
        check('transfer', 'transfer IS NULL OR ' + in_list('transfer', VIDEO_TRANSFERS)),
        check(
            'rotation_deg',
            'rotation_deg IS NULL OR rotation_deg IN ('
            + ', '.join(map(str, VIDEO_ROTATIONS))
            + ')',
        ),
        check('start_offset_s', 'start_offset_s IS NULL OR start_offset_s >= 0'),
    )

    video_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    content_key: Mapped[str]
    path: Mapped[str]
    capture: Mapped[Any | None] = mapped_column(JSONB)
    has_track: Mapped[bool] = mapped_column(server_default=text('false'))
    source_state: Mapped[str] = mapped_column(server_default='present')
    scanned_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    start_utc: Mapped[dt.datetime | None]
    end_utc: Mapped[dt.datetime | None]
    # The tracks reader (``TRACKS_READER_VERSION``) that stored the embedded track; the scan reads a
    # file again when it is not the current one. NULL: stored before the versions (0019l).
    tracks_reader: Mapped[str | None]
    # Seconds from the start of the container's movie timeline to the presentation start (FFmpeg's ``start_time``,
    # the base of every stored video time). NULL: not read (another container, or stored before ``tracks@9``).
    start_offset_s: Mapped[float | None] = mapped_column(REAL)
    # Chapter 14 (0037): a video is a ``photos`` row (``media_kind = 'video'``) and these are its stream and
    # analysis facts. The scan registers the photo first.
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    analysed_at: Mapped[dt.datetime | None]
    """Set after the last analysis window; ``NULL``: not analysed (or analysis is under way)."""
    analysis_version: Mapped[str | None]
    poster_t_s: Mapped[float | None] = mapped_column(REAL)
    """The time of the sampled frame the poster was cut from."""
    storyboard: Mapped[Any | None] = mapped_column(JSONB)
    """The storyboard's interval, tile size and sheet keys; ``NULL``: none written."""
    analysed_to_s: Mapped[float | None] = mapped_column(REAL)
    """The resume point of the analysis: the media time its last committed window reached."""
    requested_choice: Mapped[Any | None] = mapped_column(JSONB)
    """The video choice this video asked for; ``NULL``: it follows the library's."""
    analysed_choice: Mapped[Any | None] = mapped_column(JSONB)
    """The choice and the models its stored frames were made with; ``NULL``: analysed before choices were recorded."""
    analysed_stages: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    """The stages its stored frames were made with; ``NULL``: never analysed."""
    sample_every_s: Mapped[float | None] = mapped_column(REAL)
    """The interval of its stored frames; ``NULL`` reads as 2 s."""
    reanalyse_from_zero: Mapped[bool] = mapped_column(server_default=text('false'))
    """A re-analysis is open: the job starts at 0 s and drops the stored outputs in its first window."""
    confirmed_losses: Mapped[Any | None] = mapped_column(JSONB)
    """The losses (``[kind, stage]`` pairs) the person confirmed when the re-analysis was opened; the job refuses only a
    loss outside them (a model removed since). ``NULL``: none confirmed. Cleared by the run's first window."""
    refusal_basis: Mapped[str | None]
    """What the engine's last refusal of this video's tasks was made under (a hash of the choice, the models and the
    engines' task versions); the nightly pass opens the video again only when it changed. ``NULL``: none."""


Index('ix_library_videos_recent', LibraryVideo.project_id, LibraryVideo.video_key.desc())
# L-V1: GET {L}/tracks/{track_id}/videos, the videos inside a track's time range
Index(
    'ix_library_videos_time',
    LibraryVideo.project_id,
    LibraryVideo.start_utc,
    LibraryVideo.video_key,
    postgresql_where=text('start_utc IS NOT NULL'),
)

# CU3 (chapter 9, lane L-CU) and V13 (chapter 14): large videos, biggest first; a video's trash is its photo's
Index('ix_library_videos_size', LibraryVideo.project_id, LibraryVideo.size_bytes.desc())


class MotionClip(VideoFactColumns, Base):
    """The stream facts of a Live photo's motion clip, by its still's ``photo_key``: no list reads them, so the clip
    is never a library item (D-F2-1). The source state is the member's ``photo_files`` row's, read by its key."""

    __tablename__ = 'motion_clips'
    __table_args__ = (
        fk_index('motion_clips', 'project_id'),
        check('transfer', 'transfer IS NULL OR ' + in_list('transfer', VIDEO_TRANSFERS)),
        check(
            'rotation_deg',
            'rotation_deg IS NULL OR rotation_deg IN ('
            + ', '.join(map(str, VIDEO_ROTATIONS))
            + ')',
        ),
    )

    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    storage_key: Mapped[str]
    """The member file's key (its ``photo_files`` row's)."""
    tracks_reader: Mapped[str]


class MediaTrack(Base):
    __tablename__ = 'media_tracks'
    __table_args__ = (
        UniqueConstraint('project_id', 'track_id', name='uq_media_tracks_track_id'),
        check('source_kind', in_list('source_kind', TRACK_SOURCE_KINDS)),
        check('policy_applied', in_list('policy_applied', TRACK_POLICIES)),
    )

    track_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    track_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    source_kind: Mapped[str]
    video_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('library_videos.video_key', ondelete='CASCADE')
    )
    file_name: Mapped[str]
    device: Mapped[str | None]
    start_utc: Mapped[dt.datetime]
    end_utc: Mapped[dt.datetime]
    n_points: Mapped[int] = mapped_column(Integer)
    min_lat: Mapped[float] = mapped_column(REAL)
    min_lon: Mapped[float] = mapped_column(REAL)
    max_lat: Mapped[float] = mapped_column(REAL)
    max_lon: Mapped[float] = mapped_column(REAL)
    simplified: Mapped[Any] = mapped_column(JSONB)
    policy_applied: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    trashed_at: Mapped[dt.datetime | None]
    source_sha256: Mapped[bytes | None]


# L-V1, L-M1b: a video's embedded tracks; also the foreign-key index of the cascade from library_videos
Index('ix_media_tracks_video', MediaTrack.video_key)
Index(
    'ix_media_tracks_start',
    MediaTrack.project_id,
    MediaTrack.start_utc.desc(),
    MediaTrack.track_key.desc(),
)
# L-A2 (0019c): the track covering a moment (range @> point), exact
Index(
    'ix_media_tracks_span',
    func.tstzrange(MediaTrack.start_utc, MediaTrack.end_utc, '[]'),
    postgresql_using='gist',
)
# L-V4 (0019f): the trash list, counts and expiry probe of tracks
Index(
    'ix_media_tracks_trashed',
    MediaTrack.project_id,
    MediaTrack.trashed_at.desc(),
    MediaTrack.track_key.desc(),
    postgresql_where=text('trashed_at IS NOT NULL'),
)


class MediaTrackPoint(Base):
    __tablename__ = 'media_track_points'
    __table_args__ = (fk_index('media_track_points', 'project_id'),)

    track_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('media_tracks.track_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    t_utc: Mapped[dt.datetime]
    lat: Mapped[float] = mapped_column(DOUBLE_PRECISION)
    lon: Mapped[float] = mapped_column(DOUBLE_PRECISION)
    alt_m: Mapped[float | None] = mapped_column(REAL)
    speed_mps: Mapped[float | None] = mapped_column(REAL)
    heading_deg: Mapped[float | None] = mapped_column(REAL)
    t_media_s: Mapped[float | None] = mapped_column(REAL)


Index('ix_media_track_points_time', MediaTrackPoint.track_key, MediaTrackPoint.t_utc)


class VideoPlayable(Base):
    """A prepared copy the browser can play (a remux, a transcode, a preview), of a video or of a Live still's clip."""

    __tablename__ = 'video_playables'
    __table_args__ = (
        # a photo's video, or a Live still's clip: one copy per mode; also the cascade's index
        UniqueConstraint('photo_key', 'mode', name='uq_video_playables_photo_mode'),
        fk_index('video_playables', 'project_id'),
        check('mode', in_list('mode', PLAYABLE_MODES)),
        check('state', in_list('state', PLAYABLE_STATES)),
        check('failure', 'failure IS NULL OR ' + in_list('failure', PLAYABLE_FAILURES)),
    )

    playable_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    mode: Mapped[str]
    state: Mapped[str]
    job_id: Mapped[uuid.UUID | None]
    ready_s: Mapped[float | None] = mapped_column(REAL)
    bytes: Mapped[int] = mapped_column(BigInteger, server_default='0')
    failure: Mapped[str | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    last_played_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    attempts: Mapped[int] = mapped_column(SmallInteger, server_default='1')
    """Which attempt this row is at the same facts (``prepare_retry``); the next one inserts one more."""
    facts_digest: Mapped[str | None]
    """``prepare_retry.facts_digest`` of the stream facts the attempt started with; ``NULL``: made before 0056."""


# L-V3a-2: the cache eviction, least recently played first, across projects (a deployment-wide read)
Index(
    'ix_video_playables_lru',
    VideoPlayable.last_played_at,
    VideoPlayable.playable_key,
    postgresql_where=text("state = 'ready'"),
)


class OrphanFile(Base):
    """A file of a photo's set (an edit or sidecar) found with no original beside it."""

    __tablename__ = 'orphan_files'
    __table_args__ = (
        UniqueConstraint('project_id', 'storage_key', name='uq_orphan_files_storage_key'),
        check('role', in_list('role', FILE_ROLES)),
        check('source_state', in_list('source_state', SOURCE_STATES)),
    )

    orphan_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    role: Mapped[str]
    storage_key: Mapped[str]
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    source_state: Mapped[str] = mapped_column(server_default='present')
    found_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class GeoPlace(Base):
    """Shared reference data (no project): the place names a position is matched against."""

    __tablename__ = 'geo_places'

    geonames_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str]
    ascii_name: Mapped[str]
    country_code: Mapped[str] = mapped_column(CHAR(2))
    admin1_code: Mapped[str | None]
    admin1_name: Mapped[str | None]
    admin2_name: Mapped[str | None]
    lat: Mapped[float] = mapped_column(DOUBLE_PRECISION)
    lon: Mapped[float] = mapped_column(DOUBLE_PRECISION)
    population: Mapped[int | None] = mapped_column(Integer)
    dataset_version: Mapped[str]
    parent_geonames_id: Mapped[int | None] = mapped_column(Integer)
    """The town this row is a district of (the seat of its municipality); a photo nearest this row is placed
    at that town. No foreign key: the loader upserts the rows in chunks. Last, as ``ADD COLUMN`` puts it."""


# revision 0055: the first name of a first-level region, by its (country, code)
Index('ix_geo_places_admin1', GeoPlace.country_code, GeoPlace.admin1_code, GeoPlace.geonames_id)
Index(
    'ix_geo_places_point',
    func.point(GeoPlace.lon, GeoPlace.lat),
    postgresql_using='gist',
)


class GeoPlaceAlias(Base):
    """Shared reference data (no project): another name a first-level region is typed by. ``key_name`` is the name
    as the parser folds it (built in SQL by the loader), first in the key so the lookup by a typed name is the key."""

    __tablename__ = 'geo_place_aliases'

    key_name: Mapped[str] = mapped_column(primary_key=True)
    country_code: Mapped[str] = mapped_column(CHAR(2), primary_key=True)
    admin1_code: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    source: Mapped[str]
    """``geonames`` (an alternate name of the region) or ``curated`` (``examples/place_aliases.json``)."""


class GeoCountryShape(Base):
    """Shared reference data (no project): one ring of a country boundary. ``ring`` 0 is the outer
    boundary of polygon ``part``, 1 and up are its holes."""

    __tablename__ = 'geo_country_shapes'

    country_geonames_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    country_code: Mapped[str] = mapped_column(CHAR(2))
    part: Mapped[int] = mapped_column(Integer, primary_key=True)
    ring: Mapped[int] = mapped_column(Integer, primary_key=True)
    outline: Mapped[str] = mapped_column(Polygon)
    dataset_version: Mapped[str]


Index(
    'ix_geo_country_shapes_box',
    func.box(GeoCountryShape.outline),
    postgresql_using='gist',
)


class ErasedOriginal(Base):
    """The tombstone of an original erased from a read-only source folder (ruling M13): its SHA-256 and
    size, per project, and nothing else. Ingest and the source scan skip it; an explicit re-add clears it."""

    __tablename__ = 'erased_originals'

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    content_sha256: Mapped[bytes] = mapped_column(primary_key=True)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    erased_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    source_key: Mapped[str | None]
    """The ``storage_key`` the photo had (set when the original was moved to the quarantine)."""
    quarantine_key: Mapped[str | None]
    """The path of the moved file inside the quarantine root; ``NULL``: the file was left in place."""
    quarantined_at: Mapped[dt.datetime | None]


# Q1 (chapter 9, lane L-QR): the quarantine list, newest first
Index(
    'ix_erased_originals_quarantine',
    ErasedOriginal.project_id,
    ErasedOriginal.quarantined_at.desc(),
    postgresql_where=text('quarantine_key IS NOT NULL'),
)
# R1 (chapter 9, lane L-QR): the files whose move was refused, newest first
Index(
    'ix_erased_originals_refused',
    ErasedOriginal.project_id,
    ErasedOriginal.erased_at.desc(),
    postgresql_where=text('source_key IS NOT NULL AND quarantine_key IS NULL'),
)
