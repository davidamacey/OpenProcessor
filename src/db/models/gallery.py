"""The gallery tables of 15a section 2.5: entities, edges and photo state.

Designed now so no later phase redesigns a table, created empty by ``0010_storage_record`` and filled
first in phase 5. Identity rows (``entities``) never change; names, hierarchy and album fields are
claims folded into ``entity_state``.
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.photos import MEDIA_KINDS, SOURCE_STATES
from src.db.models.storage_common import fk_index, project_column
from src.db.search_config import SEARCH_CONFIG
from src.db.types import NOW, UUIDV7, check, in_list
from src.domain.claim_payloads import NOTE_MAX_CHARS


ENTITY_KINDS = (
    'person', 'place', 'event', 'trip', 'album', 'keyword', 'memory', 'meaning',
    'frequent_place', 'social_group', 'holiday',
)  # fmt: skip
EDGE_SUBJECT_KINDS = ('photo', 'face', 'item')
ALBUM_SORTS = ('position', 'taken_asc', 'taken_desc')
MEMBERSHIP_SOURCES = ('machine', 'human')
PERSON_STATES = ('unassigned', 'suggested', 'assigned', 'confirmed')
FILE_ROLES = ('motion', 'edited', 'recipe', 'raw', 'sidecar', 'subtitle')
COLLECTION_KINDS = ('event', 'trip', 'album', 'memory')
# the entity kinds a typed-words search finds as collections (statement N1)
COLLECTION_WORDS = (
    f"to_tsvector('{SEARCH_CONFIG}', (((coalesce(name, '') || ' ') || coalesce(description, '')) "
    "|| ' ') || coalesce(note, ''))"
)
# the one expression of ``ix_entity_state_words`` and of statement N1: a statement that writes it
# differently cannot use the index. It is written with the parentheses PostgreSQL stores (left-associative
# ``||``) because ``alembic check`` compares the reflected text with this one
COLLECTION_WORDS_WHERE = 'kind IN (' + ', '.join(f"'{k}'" for k in COLLECTION_KINDS) + ')'


def _photo_key() -> Mapped[int]:
    return mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )


def _entity_key() -> Mapped[int]:
    return mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='CASCADE'), primary_key=True
    )


class Entity(Base):
    """People, places, events, trips, albums, keywords and memories."""

    __tablename__ = 'entities'
    __table_args__ = (
        UniqueConstraint('project_id', 'entity_id', name='uq_entities_entity_id'),
        fk_index('entities', 'cluster_uid', partial=True),
        fk_index('entities', 'successor_key', partial=True),
        check('kind', in_list('kind', ENTITY_KINDS)),
    )

    entity_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    entity_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    kind: Mapped[str]
    analyser_id: Mapped[int | None] = mapped_column(ForeignKey('analysers.analyser_id'))
    cluster_uid: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('cluster_identities.cluster_uid', ondelete='SET NULL')
    )
    geonames_id: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    machine_name: Mapped[str | None]
    """The name a machine gave the entity, written once with the row (``0019a``); ``NULL`` for a
    person's entity."""
    successor_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='SET NULL')
    )
    """The person a full grouping run gave this person's faces to, when it left this one with none (``0111``)."""


class EntityEdge(Base):
    """A machine link of a subject to an entity: a result."""

    __tablename__ = 'entity_edges'
    __table_args__ = (check('subject_kind', in_list('subject_kind', EDGE_SUBJECT_KINDS)),)

    entity_key: Mapped[int] = _entity_key()
    project_id: Mapped[uuid.UUID] = project_column()
    subject_kind: Mapped[str] = mapped_column(primary_key=True)
    subject_key: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'), primary_key=True)
    weight: Mapped[float | None] = mapped_column(REAL)


# L-P1, ER-a: the edges of one face or photo, the erasure delete
Index(
    'ix_entity_edges_subject',
    EntityEdge.project_id,
    EntityEdge.subject_kind,
    EntityEdge.subject_key,
)


class EntityState(Base):
    __tablename__ = 'entity_state'
    __table_args__ = (
        Index(
            'uq_entity_state_keyword',
            'project_id',
            'parent_key',
            'name_key',
            unique=True,
            postgresql_nulls_not_distinct=True,
            postgresql_where=text("kind = 'keyword'"),
        ),
        fk_index('entity_state', 'parent_key', partial=True),
        fk_index('entity_state', 'cover_photo_key', partial=True),
        check('sort', 'sort IS NULL OR ' + in_list('sort', ALBUM_SORTS)),
        check('note', f'note IS NULL OR char_length(note) <= {NOTE_MAX_CHARS}'),
        # N1 (0026): collections found by typed words; the statement uses COLLECTION_WORDS
        Index(
            'ix_entity_state_words',
            text(COLLECTION_WORDS),
            postgresql_using='gin',
            postgresql_where=text(COLLECTION_WORDS_WHERE),
        ),
    )

    entity_key: Mapped[int] = _entity_key()
    project_id: Mapped[uuid.UUID] = project_column()
    kind: Mapped[str]
    name: Mapped[str | None]
    name_key: Mapped[str | None]
    parent_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='CASCADE')
    )
    path: Mapped[str | None]
    description: Mapped[str | None]
    cover_photo_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='SET NULL')
    )
    sort: Mapped[str | None]
    hidden: Mapped[bool] = mapped_column(server_default=text('false'))
    merged_into: Mapped[int | None] = mapped_column(BigInteger)
    state: Mapped[str]
    member_count: Mapped[int] = mapped_column(Integer, server_default='0')
    revision: Mapped[int] = mapped_column(BigInteger)
    updated_at: Mapped[dt.datetime]
    note: Mapped[str | None]


# L-A5, L-P2: the people, album and keyword lists
Index(
    'ix_entity_state_list',
    EntityState.project_id,
    EntityState.kind,
    EntityState.member_count.desc(),
    EntityState.entity_key,
)


class MembershipState(Base):
    __tablename__ = 'membership_state'
    __table_args__ = (check('source', in_list('source', MEMBERSHIP_SOURCES)),)

    entity_key: Mapped[int] = _entity_key()
    project_id: Mapped[uuid.UUID] = project_column()
    subject_kind: Mapped[str] = mapped_column(primary_key=True)
    subject_key: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source: Mapped[str]
    position: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    weight: Mapped[float | None] = mapped_column(REAL)


# L-A2, L-A3, ER-a: a photo's albums and keywords, the keyword facet, the erasure delete by subject
Index(
    'ix_membership_state_subject',
    MembershipState.project_id,
    MembershipState.subject_kind,
    MembershipState.subject_key,
)
# L-A5 (0019d): an album's photos in the person's order
Index(
    'ix_membership_state_position',
    MembershipState.entity_key,
    MembershipState.position,
    MembershipState.subject_key,
    postgresql_where=text("subject_kind = 'photo'"),
)
# L-C7a: the best-scoring photos of one meaning, for search
Index(
    'ix_membership_state_weight',
    MembershipState.entity_key,
    MembershipState.weight.desc(),
    MembershipState.subject_key,
    postgresql_where=text("subject_kind = 'photo'"),
)


class FaceState(Base):
    __tablename__ = 'face_state'
    __table_args__ = (
        fk_index('face_state', 'project_id'),
        fk_index('face_state', 'person_entity_key', partial=True),
        # the review counts of the people screens (chapter 9): the faces in review, by project and person
        Index(
            'ix_face_state_review',
            'project_id',
            'person_entity_key',
            'face_key',
            postgresql_where=text("person_state = 'suggested'"),
        ),
        check('person_state', in_list('person_state', PERSON_STATES)),
    )

    face_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('faces.face_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    person_entity_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='SET NULL')
    )
    person_state: Mapped[str]
    assign_score: Mapped[float | None] = mapped_column(REAL)
    assign_source: Mapped[str | None]


class PhotoState(Base):
    """Fold of photo and media claims over the capture data: what the timeline and map read."""

    __tablename__ = 'photo_state'
    __table_args__ = (
        check('media_kind', in_list('media_kind', MEDIA_KINDS)),
        check('locked_hidden', 'NOT locked OR hidden'),
    )

    photo_key: Mapped[int] = _photo_key()
    project_id: Mapped[uuid.UUID] = project_column()
    taken_local: Mapped[dt.datetime | None] = mapped_column(DateTime())
    taken_utc: Mapped[dt.datetime | None] = mapped_column(DateTime())
    time_source: Mapped[str | None]
    lat: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    lon: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    location_source: Mapped[str | None]
    favourite: Mapped[bool] = mapped_column(server_default=text('false'))
    pick: Mapped[str] = mapped_column(server_default='none')
    hidden: Mapped[bool] = mapped_column(server_default=text('false'))
    archived: Mapped[bool] = mapped_column(server_default=text('false'))
    trashed_at: Mapped[dt.datetime | None]
    title: Mapped[str | None]
    caption: Mapped[str | None]
    stack_pick_group: Mapped[uuid.UUID | None]
    revision: Mapped[int] = mapped_column(BigInteger)
    updated_at: Mapped[dt.datetime]
    utility_by_metadata: Mapped[bool] = mapped_column(server_default=text('false'))
    # (the order of the revisions: 0036 adds these, 0037 the two below) a locked photo is hidden too (D13); the fold of ``locked_set`` claims, with the time of the newest lock
    locked: Mapped[bool] = mapped_column(server_default=text('false'))
    locked_at: Mapped[dt.datetime | None]
    media_kind: Mapped[str] = mapped_column(server_default='photo')
    """Folded from ``photos.media_kind``, which a claim never changes: ``video`` for a registered video."""
    trim: Mapped[Any | None] = mapped_column(JSONB)
    """The span a person kept of a video (``start_s``, ``end_s``), folded from the newest live ``video_trim``
    claim; ``NULL``: no trim. The fold is lane L-VTR's."""


_TAKEN = (
    PhotoState.project_id,
    PhotoState.taken_local.desc().nulls_last(),
    PhotoState.photo_key.desc(),
)
# L-A3: the timeline, locate, neighbours and every default-ordered list (the effective value)
Index('ix_photo_state_taken', *_TAKEN)
# L-A1, L-A2, L-A5: the Favourites album and its count
Index('ix_photo_state_favourite', *_TAKEN, postgresql_where=text('favourite'))
# L-A3, L-F2: the Hidden and Archived lists
Index('ix_photo_state_hidden_archived', *_TAKEN, postgresql_where=text('hidden OR archived'))
# A13 (chapter 13): the locked folder of a library, on the timeline order
Index('ix_photo_state_locked', *_TAKEN, postgresql_where=text('locked'))
# L-A1: the trash list, newest trashed first, and the daily expiry
Index(
    'ix_photo_state_trashed',
    PhotoState.project_id,
    PhotoState.trashed_at.desc(),
    PhotoState.photo_key.desc(),
    postgresql_where=text('trashed_at IS NOT NULL'),
)
# L-A3: the order "added"
Index('ix_photo_state_added', PhotoState.project_id, PhotoState.photo_key.desc())
# V1 (chapter 14): the Videos view and the media-type filter, the timeline order over the videos only
Index('ix_photo_state_videos', *_TAKEN, postgresql_where=text("media_kind = 'video'"))
# the graph's reads of located photos: grouped by local date and cell, and the neighbours in time of an
# event with no position of its own
Index(
    'ix_photo_state_located_taken',
    PhotoState.project_id,
    PhotoState.taken_local,
    PhotoState.photo_key,
    postgresql_where=text('lat IS NOT NULL'),
)
# L-A6: the library map cells and the photos along a track
Index(
    'ix_photo_state_location',
    func.point(PhotoState.lon, PhotoState.lat),
    postgresql_using='gist',
    postgresql_where=text('lat IS NOT NULL'),
)


class PhotoFile(Base):
    """The other files of one photo (motion, edited, recipe, raw, sidecar)."""

    __tablename__ = 'photo_files'
    __table_args__ = (
        fk_index('photo_files', 'project_id'),
        # revision 0108: whether a file is still held as a member of some photo
        Index('ix_photo_files_storage_key', 'project_id', 'storage_key'),
        # ER-a: the shared-original count before a kept original is removed
        Index(
            'ix_photo_files_sha256',
            'project_id',
            'content_sha256',
            postgresql_where=text('content_sha256 IS NOT NULL'),
        ),
        check('role', in_list('role', FILE_ROLES)),
        check('source_state', in_list('source_state', SOURCE_STATES)),
    )

    photo_key: Mapped[int] = _photo_key()
    project_id: Mapped[uuid.UUID] = project_column()
    role: Mapped[str] = mapped_column(primary_key=True)
    storage_key: Mapped[str] = mapped_column(primary_key=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    content_sha256: Mapped[bytes | None] = mapped_column(LargeBinary)
    source_state: Mapped[str] = mapped_column(server_default='present')
    recipe: Mapped[Any | None] = mapped_column(JSONB)


class PhotoDerivative(Base):
    __tablename__ = 'photo_derivatives'
    __table_args__ = (fk_index('photo_derivatives', 'project_id'),)

    photo_key: Mapped[int] = _photo_key()
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    thumbhash: Mapped[bytes | None] = mapped_column(LargeBinary)
    aspect: Mapped[float] = mapped_column(REAL)
    grid_key: Mapped[str | None]
    at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class PhotoSignal(Base):
    __tablename__ = 'photo_signals'
    __table_args__ = (
        fk_index('photo_signals', 'project_id'),
        # L-B3: the culling suggestions, photos below the blur limit
        Index(
            'ix_photo_signals_blur',
            'project_id',
            'sharpness',
            postgresql_where=text('sharpness IS NOT NULL'),
        ),
        # C2 (audit F1): the rare set of photos whose colours are not read yet, what ``GET colours`` counts
        Index(
            'ix_photo_signals_no_colours',
            'project_id',
            'photo_key',
            postgresql_where=text('NOT colours_read'),
        ),
    )

    photo_key: Mapped[int] = _photo_key()
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    sharpness: Mapped[float | None] = mapped_column(REAL)
    exposure: Mapped[float | None] = mapped_column(REAL)
    colours_read: Mapped[bool] = mapped_column(server_default=text('false'))
    """The signals branch counted colours under the current rule; the colours are the photo's ``photo_colours``
    rows (none when no colour is prominent). ``false`` for a failed branch and for a photo ingested before."""


class PhotoFaceTrait(Base):
    """What a photo's main faces show, counted: one row exactly when the expressions stage ran on the photo (a photo
    with no face has a row of zeros, so "no face" and "not judged" differ). Its own table, not ``photo_signals``: that
    row belongs to the signals writer and exists with faces off."""

    __tablename__ = 'photo_face_traits'
    __table_args__ = (
        fk_index('photo_face_traits', 'project_id'),
        check('judged', 'judged_faces >= 0'),
        check('closed', 'closed_faces BETWEEN 0 AND judged_faces'),
        check('smiling', 'smiling_faces BETWEEN 0 AND judged_faces'),
        # the library's ``smiling`` filter: a range of one partial index
        Index(
            'ix_photo_face_traits_smiling',
            'project_id',
            'photo_key',
            postgresql_where=text('smiling_faces > 0'),
        ),
    )

    photo_key: Mapped[int] = _photo_key()
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    judged_faces: Mapped[int] = mapped_column(SmallInteger)
    closed_faces: Mapped[int] = mapped_column(SmallInteger)
    smiling_faces: Mapped[int] = mapped_column(SmallInteger)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class PhotoFocusGrid(Base):
    """The sharpness of a photo's cells, one byte each, row by row: a 768-byte value that would make ``photo_signals``
    about 30 times wider, so it has its own table."""

    __tablename__ = 'photo_focus_grids'
    __table_args__ = (
        fk_index('photo_focus_grids', 'project_id'),
        check('size', 'cols BETWEEN 1 AND 32 AND rows BETWEEN 1 AND 32'),
        check('grid', 'octet_length(grid) = cols * rows'),
    )

    photo_key: Mapped[int] = _photo_key()
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    cols: Mapped[int] = mapped_column(SmallInteger)
    rows: Mapped[int] = mapped_column(SmallInteger)
    grid: Mapped[bytes] = mapped_column(LargeBinary)


class PhotoColour(Base):
    """A colour a photo clearly shows and how strongly (``pick_colours``): up to three rows per photo, the
    strongest colours only. The primary key leads with the photo, so deleting a photo finds its rows;
    ``ix_photo_colours_strength`` serves both the filter and the list of one colour, strongest first."""

    __tablename__ = 'photo_colours'
    __table_args__ = (
        check('colour', 'colour BETWEEN 0 AND 10'),
        check('strength', 'strength > 0 AND strength <= 1'),
        fk_index('photo_colours', 'project_id'),
        # the photos of a colour, and the list of one colour ranked by strength
        Index(
            'ix_photo_colours_strength',
            'project_id',
            'colour',
            text('strength DESC'),
            text('photo_key DESC'),
        ),
    )

    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = _photo_key()
    colour: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    """The :data:`src.domain.colours.PALETTE` index."""
    strength: Mapped[float] = mapped_column(REAL)
    """``0 < strength <= 1``: half the colour's share of the picture, half its share of the centre box."""


class PhotoPlace(Base):
    """A result of the effective position: recomputed when a position claim changes it."""

    __tablename__ = 'photo_places'
    __table_args__ = (
        fk_index('photo_places', 'project_id'),
        # L-A6: the place filter and the place lists with counts
        Index('ix_photo_places_filter', 'project_id', 'country_code', 'admin1', 'geonames_id'),
        # PL1 (chapter 9, lane L-PL): the ``point`` place filter and the landmark list
        Index(
            'ix_photo_places_point',
            'project_id',
            'point_gers_id',
            postgresql_where=text('point_gers_id IS NOT NULL'),
        ),
    )

    photo_key: Mapped[int] = _photo_key()
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    geonames_id: Mapped[int | None] = mapped_column(Integer)
    country_code: Mapped[str | None]
    admin1: Mapped[str | None]
    admin2: Mapped[str | None]
    locality: Mapped[str | None]
    point_gers_id: Mapped[uuid.UUID | None]
    """The stable id (Overture's GERS id) of the nearest ``geo_points`` landmark within 100 m. No foreign key:
    the table is replaced whole, and an id a later release drops names nothing until the place job runs again;
    the row ordinal of ``geo_points`` is never kept, it is renumbered by every load."""
