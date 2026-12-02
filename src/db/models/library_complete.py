"""The tables of the library completeness chapter (chapter 9): health findings, imports, rules, the tree, queues.

Created by ``0031_library_completeness``. Inside, rows join by their integer key. Every table carries
``project_id`` and the forced row-level-security policy of ``schema_0010`` except ``queue_controls`` (one
row per queue of the deployment) and ``geo_points`` (shared reference data, like ``geo_places``). The
docstring of each class names the statement its indexes serve; a foreign key that no key leads with has its
own index named ``ix_<table>_<column>``.
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    ForeignKey,
    Identity,
    Index,
    Integer,
    PrimaryKeyConstraint,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.config.queue import TaskQueues
from src.db.base import Base
from src.db.models.storage_common import fk_index, project_column
from src.db.types import EMPTY_OBJECT, NOW, Xid8, check, in_list


HEALTH_KINDS = (
    'unknown_file',
    'missing_original',
    'checksum_mismatch',
    'orphan_derived',
    'root_unmounted',
)
IMPORT_SOURCE_KINDS = ('takeout', 'immich', 'apple_photos', 'phone')
IMPORT_SUBJECT_KINDS = ('photo', 'album', 'person')


class LibraryHealthFinding(Base):
    """One problem the nightly health job found. ``dismissed_at`` is a person's "hide"; ``resolved_at`` is
    a later run seeing it fixed. H2 reads the open findings and H2b the closed ones, newest first, through
    their two partial indexes; H3 is the idempotent upsert and the resolve, through
    ``uq_library_health_findings_target``."""

    __tablename__ = 'library_health_findings'
    __table_args__ = (
        check('kind', in_list('kind', HEALTH_KINDS)),
        Index(
            'ix_library_health_open',
            'project_id',
            text('finding_key DESC'),
            postgresql_where=text('dismissed_at IS NULL AND resolved_at IS NULL'),
        ),
        Index(
            'ix_library_health_closed',
            'project_id',
            text('finding_key DESC'),
            postgresql_where=text('dismissed_at IS NOT NULL OR resolved_at IS NOT NULL'),
        ),
        fk_index('library_health_findings', 'photo_key', partial=True),
        fk_index('library_health_findings', 'job_id', partial=True),
    )

    finding_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey('jobs.id', ondelete='SET NULL'))
    kind: Mapped[str]
    photo_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    path: Mapped[str | None]
    detail: Mapped[Any] = mapped_column(JSONB, server_default=EMPTY_OBJECT)
    found_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    dismissed_at: Mapped[dt.datetime | None]
    resolved_at: Mapped[dt.datetime | None]


Index(
    'uq_library_health_findings_target',
    LibraryHealthFinding.project_id,
    LibraryHealthFinding.kind,
    func.coalesce(LibraryHealthFinding.photo_key, 0),
    func.coalesce(LibraryHealthFinding.path, ''),
    unique=True,
)


class QueueControl(Base):
    """A paused queue (deployment-wide, no project): the truth the worker's claim and the reaper read. A
    queue with no row, or with ``paused_at`` null, runs. J1 reads the whole table (one row per queue)."""

    __tablename__ = 'queue_controls'
    __table_args__ = (check('queue', in_list('queue', TaskQueues.ALL)),)

    queue: Mapped[str] = mapped_column(primary_key=True)
    paused_at: Mapped[dt.datetime | None]
    paused_by: Mapped[str | None]


class LibraryStatistics(Base):
    """The snapshot ``GET {L}/statistics`` serves. S1 reads it by the primary key and the statistics job
    upserts it."""

    __tablename__ = 'library_statistics'

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    computed_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    body: Mapped[Any] = mapped_column(JSONB)


class LibraryImportItem(Base):
    """One item a person brought in from another library or a phone (``takeout``, ``immich``,
    ``phone``), with the values that import sent (``fields``), which a re-run compares against. I1 is
    the idempotent upsert by the primary key; the two partial indexes serve the erasure of a photo or
    a person."""

    __tablename__ = 'library_import_items'
    __table_args__ = (
        check('source_kind', in_list('source_kind', IMPORT_SOURCE_KINDS)),
        check('subject_kind', in_list('subject_kind', IMPORT_SUBJECT_KINDS)),
        check('one_subject', '(photo_key IS NULL) <> (entity_key IS NULL)'),
        Index(
            'ix_library_import_items_recent',
            'project_id',
            'imported_at',
            'source_kind',
            'subject_kind',
            'source_ref',
        ),
        Index(
            'ix_library_import_items_op',
            'project_id',
            'op_id',
            postgresql_where=text('op_id IS NOT NULL'),
        ),
        fk_index('library_import_items', 'photo_key', partial=True),
        fk_index('library_import_items', 'entity_key', partial=True),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    source_kind: Mapped[str] = mapped_column(primary_key=True)
    subject_kind: Mapped[str] = mapped_column(primary_key=True)
    source_ref: Mapped[str] = mapped_column(primary_key=True)
    photo_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    entity_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='CASCADE')
    )
    fields: Mapped[Any] = mapped_column(JSONB)
    op_id: Mapped[uuid.UUID | None]
    job_id: Mapped[uuid.UUID | None]
    imported_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class AutomationRun(Base):
    """A rule's action done once on a photo. A1 is the "acted once" insert by the primary key
    ``(rule_id, action_id, photo_key)``; ``ix_automation_runs_photo`` serves the erasure of a photo."""

    __tablename__ = 'automation_runs'
    __table_args__ = (
        PrimaryKeyConstraint('rule_id', 'action_id', 'photo_key', name='pk_automation_runs'),
        Index('ix_automation_runs_photo', 'photo_key'),
        fk_index('automation_runs', 'project_id'),
    )

    project_id: Mapped[uuid.UUID] = project_column()
    rule_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('config_documents.id', ondelete='CASCADE')
    )
    action_id: Mapped[str]
    action: Mapped[str]
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    op_id: Mapped[uuid.UUID]
    ran_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class AutomationCursor(Base):
    """Where a rule's next run starts: ``(after_xid, after_key)``, the transaction and the key of the last row
    walked. A2 reads and writes it by the primary key; it goes with the rule's document."""

    __tablename__ = 'automation_cursors'
    __table_args__ = (fk_index('automation_cursors', 'project_id'),)

    rule_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('config_documents.id', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    rule_revision: Mapped[int] = mapped_column(Integer)
    after_xid: Mapped[int] = mapped_column(Xid8(), server_default=text("'0'"))
    after_key: Mapped[int] = mapped_column(BigInteger, server_default=text('0'))
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class StorageTreeLink(Base):
    """The hard link of one uploaded original in the readable tree. T1 reads the links of a project for
    collisions and the rebuild through ``uq_storage_tree_links_link_path``."""

    __tablename__ = 'storage_tree_links'
    __table_args__ = (
        UniqueConstraint('project_id', 'link_path', name='uq_storage_tree_links_link_path'),
    )

    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    link_path: Mapped[str]
    template_rev: Mapped[int] = mapped_column(Integer)
    written_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class GeoPoint(Base):
    """Shared reference data (no project): a landmark a photo's place can name ("near the Eiffel Tower"),
    replaced whole by each data release. PL1 reads the nearest point through ``ix_geo_points_point``; a landmark is
    found by its id through ``uq_geo_points_gers_id``."""

    __tablename__ = 'geo_points'
    __table_args__ = (UniqueConstraint('gers_id', name='uq_geo_points_gers_id'),)

    point_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    """The row's ordinal in its load: internal, renumbered by every load, never stored elsewhere."""
    gers_id: Mapped[uuid.UUID]
    """Overture's stable GERS id: the landmark's public key (``point:<gers_id>``) and what ``photo_places`` keeps."""
    name: Mapped[str]
    kind: Mapped[str]
    lat: Mapped[float] = mapped_column(DOUBLE_PRECISION)
    lon: Mapped[float] = mapped_column(DOUBLE_PRECISION)
    dataset_version: Mapped[str]


Index('ix_geo_points_point', func.point(GeoPoint.lon, GeoPoint.lat), postgresql_using='gist')
