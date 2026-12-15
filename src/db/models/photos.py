"""Photos and where they came from (15a section 2.1), and the capture data read from the file.

One row per stored photo per project. ``image_id`` is the wire id (32 hex digits stored as ``uuid``, rendered back by
:mod:`src.domain.wire_ids`): it is derived from the content at first ingest and stays the photo's id when a folder
file is edited in place; the content is ``content_sha256``. The revision that creates the tables, with their
policies, is ``0010_storage_record``.
"""

import datetime as dt
import uuid
from typing import Any, Final, get_args

from sqlalchemy import (
    BigInteger,
    Computed,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.storage_common import fk_index, project_column
from src.db.types import EMPTY_ARRAY, NOW, Xid8, check, in_list
from src.domain.camera_clock import DIGEST_SQL, PRESENT_SQL
from src.domain.phone_words import HdrKind


SOURCE_STATES = ('present', 'moved', 'missing')
PHOTO_PROJECTIONS = ('equirectangular',)
"""The projections a file's metadata names for a 360 photo (the ``GPano`` ``ProjectionType`` value)."""
HDR_KINDS: Final[tuple[str, ...]] = get_args(HdrKind)
"""What a file says about its high dynamic range (chapter 17): ``none``, a ``gain_map`` (Apple's, Adobe's or
ISO 21496-1), or a ``pq`` or ``hlg`` transfer; ``NULL`` in the column means not read yet."""
MEDIA_KINDS = ('photo', 'video')
"""What a ``photos`` row holds: a picture, or a video registered as a library item (chapter 14)."""
PROVENANCE_KINDS = ('import', 'combine')
LABEL_STATES = ('labeled', 'negative', 'unlabeled')
CAPTION_TEXT_MAX: Final = 500
"""The longest machine caption stored, in characters (the check of ``photo_machine_captions.text``)."""
CAPTION_LABEL_MAX: Final = 200


class Photo(Base):
    """One stored photo per content per project (replaces ``image_contents`` and the images document)."""

    __tablename__ = 'photos'
    __table_args__ = (
        UniqueConstraint('project_id', 'image_id', name='uq_photos_image_id'),
        Index(
            'uq_photos_sha256',
            'project_id',
            'content_sha256',
            unique=True,
            postgresql_where=text('content_sha256 IS NOT NULL'),
        ),
        fk_index('photos', 'ingest_job_id', partial=True),
        check('imohash', 'length(imohash) = 16'),
        check('content_sha256', 'content_sha256 IS NULL OR length(content_sha256) = 32'),
        check('size', 'size_bytes >= 0'),
        check('width', 'width > 0'),
        check('height', 'height > 0'),
        check('frame', 'frame BETWEEN 1 AND 8'),
        check('source_state', in_list('source_state', SOURCE_STATES)),
        check('media_kind', in_list('media_kind', MEDIA_KINDS)),
    )

    photo_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    image_id: Mapped[uuid.UUID]
    imohash: Mapped[bytes] = mapped_column(LargeBinary)
    content_sha256: Mapped[bytes | None] = mapped_column(LargeBinary)
    storage_key: Mapped[str]
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    frame: Mapped[int] = mapped_column(SmallInteger)
    source_state: Mapped[str] = mapped_column(server_default='present')
    decode_route: Mapped[str]
    source: Mapped[str]
    source_identifier: Mapped[str | None]
    ingest_run_tag: Mapped[str | None]
    ingest_job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('jobs.id', ondelete='SET NULL')
    )
    ingest_request_id: Mapped[str | None]
    client_metadata: Mapped[Any | None] = mapped_column(JSONB)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    checked_at: Mapped[dt.datetime | None]
    """The last checksum check of the original (the nightly health job); ``NULL``: never checked."""
    added_xid: Mapped[int] = mapped_column(Xid8(), server_default=text('pg_current_xact_id()'))
    """The transaction that stored the photo: the rules walk photos by ``(added_xid, photo_key)``."""
    media_kind: Mapped[str] = mapped_column(server_default='photo')
    """``video`` for a video registered as a library item; its stream facts are in ``library_videos`` by
    ``photo_key``. Written once at registration; ``photo_state.media_kind`` is folded from it."""
    source_version: Mapped[str | None]
    """``<mtime_ns>:<size>`` of the folder file the current content came from (the version the Rust front hashed);
    ``NULL``: unknown (stored before revision 0045, or no folder file). Written by ingest and by the
    ``source_backfill`` job's ``source_version`` step, never by a client."""


Index('ix_photos_project_photo', Photo.project_id, Photo.photo_key)
Index('ix_photos_created_brin', Photo.created_at, postgresql_using='brin')
Index(
    'ix_photos_source_identifier',
    Photo.project_id,
    Photo.source_identifier,
    postgresql_where=text('source_identifier IS NOT NULL'),
)
Index('ix_photos_storage_key', Photo.project_id, Photo.storage_key, Photo.photo_key)
# F1 to F3 (chapter 9, lane L-FT): the folder tree. A folder is a prefix of ``storage_key`` and the database
# collation is linguistic, so every folder read compares ``storage_key COLLATE "C"`` over this index. The
# migration (``schema_0031.indexes``) builds ``storage_key COLLATE "C"`` as a collated column, not an
# expression, so a count is an index-only scan. The model lists the plain column because Alembic's
# reflection returns a collated column as its plain name and would report the collation as a difference;
# ``tests/db/test_library9_schema.py`` reads ``pg_index.indcollation`` instead.
Index('ix_photos_storage_key_c', Photo.project_id, Photo.storage_key, Photo.photo_key)
# A3 (lane L-RU): the pipeline triggers' cursor walk, photos after an ``(added_xid, photo_key)`` cursor
Index('ix_photos_added_xid', Photo.project_id, Photo.added_xid, Photo.photo_key)
# H1 (lane L-HR): the next photos to check, never-checked first
Index(
    'ix_photos_checked',
    Photo.project_id,
    Photo.checked_at.asc().nulls_first(),
    Photo.photo_key,
)
# H4 (lane L-HR): the photos whose original the product kept, in key order (see ``schema_0031.indexes``)
Index(
    'ix_photos_uploaded',
    Photo.project_id,
    Photo.photo_key,
    postgresql_where=text("starts_with(storage_key, 'store/')"),
)
Index(
    'ix_photos_run_tag',
    Photo.project_id,
    Photo.ingest_run_tag,
    postgresql_where=text('ingest_run_tag IS NOT NULL'),
)


class PhotoProvenance(Base):
    """Import and combine provenance: one row per photo and source."""

    __tablename__ = 'photo_provenance'
    __table_args__ = (
        Index(
            'uq_photo_provenance_source',
            'photo_key',
            'kind',
            'import_id',
            'origin_project_slug',
            'origin_image_id',
            unique=True,
            postgresql_nulls_not_distinct=True,
        ),
        fk_index('photo_provenance', 'project_id'),
        fk_index('photo_provenance', 'import_id', partial=True),
        Index(
            'ix_photo_provenance_import_walk',
            'import_id',
            'provenance_key',
            postgresql_where=text('import_id IS NOT NULL'),
        ),
        fk_index('photo_provenance', 'combine_job_id', partial=True),
        # ER-b: the copies of an erased library photo in other projects, by (slug, image id)
        Index(
            'ix_photo_provenance_origin',
            'origin_project_slug',
            'origin_image_id',
            postgresql_where=text('origin_image_id IS NOT NULL'),
        ),
        check('kind', in_list('kind', PROVENANCE_KINDS)),
        check('label_state', 'label_state IS NULL OR ' + in_list('label_state', LABEL_STATES)),
        check('import_kind', "(kind = 'import') = (import_id IS NOT NULL)"),
    )

    provenance_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    photo_key: Mapped[int] = mapped_column(ForeignKey('photos.photo_key', ondelete='CASCADE'))
    project_id: Mapped[uuid.UUID] = project_column()
    kind: Mapped[str]
    import_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('dataset_imports.id', ondelete='CASCADE')
    )
    combine_job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('combine_runs.job_id', ondelete='SET NULL')
    )
    dataset_split: Mapped[str | None]
    source_stem: Mapped[str | None]
    stratum: Mapped[str | None]
    hard_negative: Mapped[bool] = mapped_column(server_default=text('false'))
    label_state: Mapped[str | None]
    negative_for: Mapped[list[str]] = mapped_column(ARRAY(Text()), server_default=EMPTY_ARRAY)
    origin_project_slug: Mapped[str | None]
    origin_image_id: Mapped[uuid.UUID | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    origin_t_s: Mapped[float | None] = mapped_column(REAL)
    """Where in the origin video a copied still was taken, in seconds (revision 0079 adds the column last)."""


class PhotoMachineCaption(Base):
    """The short caption a vision model wrote for a photo (plan 23, card F18a): one row per photo, written by the
    ``library_captions`` job only. It is never ``photo_state.caption``, which is the person's own text; the info panel
    shows it labelled as the model's and the word search reads it while the library's ``machine_captions`` setting is
    on. Revision ``0102_photo_machine_captions``."""

    __tablename__ = 'photo_machine_captions'
    __table_args__ = (
        # the primary key leads with the project, so the project's foreign key needs no index of its own
        fk_index('photo_machine_captions', 'photo_key'),
        check('text', f'length(text) BETWEEN 1 AND {CAPTION_TEXT_MAX}'),
        check('model_label', f'length(model_label) BETWEEN 1 AND {CAPTION_LABEL_MAX}'),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    text: Mapped[str]
    model_label: Mapped[str]
    """The catalogue name of the model that wrote ``text``, as the info panel labels it."""
    made_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class PhotoCapture(Base):
    """Capture data read from the file; the position only under the location policy."""

    __tablename__ = 'photo_capture'
    __table_args__ = (
        # revision 0055: ``max(photo_key)`` of a project (the report's newest capture) and the project's foreign
        # key in one: it replaces ``ix_photo_capture_project_id``
        Index('ix_photo_capture_project_key', 'project_id', 'photo_key'),
        check('position_pair', '(lat IS NULL) = (lon IS NULL)'),
        check('projection', 'projection IS NULL OR ' + in_list('projection', PHOTO_PROJECTIONS)),
        check('hdr_kind', 'hdr_kind IS NULL OR ' + in_list('hdr_kind', HDR_KINDS)),
    )

    photo_key: Mapped[int] = mapped_column(
        ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    taken_local: Mapped[dt.datetime | None] = mapped_column(DateTime())
    taken_utc: Mapped[dt.datetime | None] = mapped_column(DateTime())
    offset_minutes: Mapped[int | None] = mapped_column(SmallInteger)
    time_source: Mapped[str | None]
    offset_source: Mapped[str | None]
    time_precision: Mapped[str | None]
    camera_make: Mapped[str | None]
    camera_model: Mapped[str | None]
    lens_model: Mapped[str | None]
    focal_length_mm: Mapped[float | None] = mapped_column(REAL)
    focal_length_35mm: Mapped[float | None] = mapped_column(REAL)
    orientation: Mapped[int | None] = mapped_column(SmallInteger)
    exif_status: Mapped[str]
    has_location: Mapped[bool] = mapped_column(server_default=text('false'))
    lat: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    lon: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    altitude_m: Mapped[float | None] = mapped_column(REAL)
    location_accuracy_m: Mapped[float | None] = mapped_column(REAL)
    heading_deg: Mapped[float | None] = mapped_column(REAL)
    location_precision: Mapped[str | None]
    burst_id: Mapped[str | None]
    camera_serial: Mapped[str | None]
    software: Mapped[str | None]
    title: Mapped[str | None]
    caption: Mapped[str | None]
    keywords_read: Mapped[list[str] | None] = mapped_column(ARRAY(Text()))
    gps_speed_mps: Mapped[float | None] = mapped_column(REAL)
    gps_direction_ref: Mapped[str | None]
    gps_datum: Mapped[str | None]
    projection: Mapped[str | None]
    """``equirectangular`` for a 360 photo (``GPano`` ``ProjectionType``); ``NULL`` for any other."""
    content_identifier: Mapped[str | None]
    """Apple's ``ContentIdentifier`` of a still: the key that pairs a Live Photo's still with its clip."""
    hdr_kind: Mapped[str | None]
    """What the file says about its high dynamic range (``HDR_KINDS``); ``NULL`` until the capture reader has read it."""
    camera_digest: Mapped[str | None] = mapped_column(Computed(DIGEST_SQL, persisted=True))
    """The digest of the camera body's key (:mod:`src.domain.camera_clock`), written by the database; ``NULL`` for a
    photo of no known body."""


Index(
    'ix_photo_capture_taken',
    PhotoCapture.project_id,
    PhotoCapture.taken_local.desc().nulls_last(),
    PhotoCapture.photo_key.desc(),
)
Index(
    'ix_photo_capture_location',
    func.point(PhotoCapture.lon, PhotoCapture.lat),
    postgresql_using='gist',
    postgresql_where=text('lat IS NOT NULL'),
)
# L-M2: batch time shift by camera
Index(
    'ix_photo_capture_serial',
    PhotoCapture.project_id,
    PhotoCapture.camera_serial,
    postgresql_where=text('camera_serial IS NOT NULL'),
)
# L-Q1 statement U4: the distinct (make, model) pairs of a library, a loose index scan (revision 0032)
Index(
    'ix_photo_capture_camera',
    PhotoCapture.project_id,
    PhotoCapture.camera_make,
    PhotoCapture.camera_model,
    postgresql_where=text('camera_model IS NOT NULL'),
)
# plan 17 section 8: a body's photos in key order, by the digest of its key (revision 0088)
Index(
    'ix_photo_capture_camera_digest',
    PhotoCapture.project_id,
    PhotoCapture.camera_digest,
    PhotoCapture.photo_key,
    postgresql_where=text(PRESENT_SQL),
)
