"""Dataset uploads and imports, combine runs, ingest sources, label operations and holdout freezes."""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import BigInteger, ForeignKey, Index, Integer, SmallInteger, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import fk_index, fk_index_on
from src.db.types import EMPTY_OBJECT, NOW, UUIDV7, check, in_list


UPLOAD_STATUSES = ('receiving', 'received', 'extracting', 'extracted', 'failed', 'expired')
IMPORT_IMAGE_STATUSES = ('pending', 'written', 'skipped', 'failed', 'undone')
HOLDOUT_MODES = ('union', 'recompute', 'drop')
INGEST_FILE_STATUSES = ('pending', 'claimed', 'done', 'failed', 'skipped')
LABEL_OPERATION_STATUSES = ('writing', 'written', 'undoing', 'undone', 'failed')


class DatasetUpload(Base):
    __tablename__ = 'dataset_uploads'
    __table_args__ = (
        check('size_bytes', 'size_bytes >= 0'),
        check('status', in_list('status', UPLOAD_STATUSES)),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey('projects.id', ondelete='CASCADE'))
    filename: Mapped[str]
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str | None]
    storage_key: Mapped[str] = mapped_column(unique=True)
    status: Mapped[str]
    extract_job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('jobs.id', ondelete='SET NULL')
    )
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    expires_at: Mapped[dt.datetime]


class DatasetImport(Base):
    __tablename__ = 'dataset_imports'
    __table_args__ = (check('one_source', '(upload_id IS NULL) <> (source_key IS NULL)'),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey('projects.id', ondelete='CASCADE'))
    job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('jobs.id', ondelete='SET NULL'), unique=True
    )
    undo_job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('jobs.id', ondelete='SET NULL')
    )
    upload_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('dataset_uploads.id', ondelete='SET NULL')
    )
    source_key: Mapped[str | None]
    dataset_name: Mapped[str | None]
    format: Mapped[str]
    mapping: Mapped[Any] = mapped_column(JSONB)
    options: Mapped[Any] = mapped_column(JSONB)
    scan: Mapped[Any | None] = mapped_column(JSONB)
    report: Mapped[Any | None] = mapped_column(JSONB)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    undone_at: Mapped[dt.datetime | None]


class DatasetImportImage(Base):
    __tablename__ = 'dataset_import_images'
    __table_args__ = (
        check('status', in_list('status', IMPORT_IMAGE_STATUSES)),
        Index(
            'ix_dataset_import_images_pending',
            'import_id',
            postgresql_where=text("status = 'pending'"),
        ),
        fk_index('dataset_import_images', 'photo_key', partial=True),
    )

    import_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('dataset_imports.id', ondelete='CASCADE'), primary_key=True
    )
    image_key: Mapped[str] = mapped_column(primary_key=True)
    photo_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='SET NULL')
    )
    status: Mapped[str]
    error: Mapped[str | None]
    detail: Mapped[Any] = mapped_column(JSONB, server_default=EMPTY_OBJECT)


class CombineRun(Base):
    __tablename__ = 'combine_runs'
    __table_args__ = (check('holdout_mode', in_list('holdout_mode', HOLDOUT_MODES)),)

    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('jobs.id', ondelete='CASCADE'), primary_key=True
    )
    target_project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE')
    )
    holdout_mode: Mapped[str]
    class_mapping: Mapped[Any] = mapped_column(JSONB)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class CombineSource(Base):
    __tablename__ = 'combine_sources'
    __table_args__ = (check('position', 'position BETWEEN 0 AND 7'),)

    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('combine_runs.job_id', ondelete='CASCADE'), primary_key=True
    )
    position: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    source_project_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('projects.id', ondelete='SET NULL')
    )
    source_slug: Mapped[str]


class IngestSource(Base):
    __tablename__ = 'ingest_sources'
    __table_args__ = (
        UniqueConstraint('project_id', 'name', name='uq_ingest_sources_project_id_name'),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey('projects.id', ondelete='CASCADE'))
    name: Mapped[str]
    kind: Mapped[str]
    config: Mapped[Any] = mapped_column(JSONB)
    schedule: Mapped[Any] = mapped_column(JSONB)
    enabled: Mapped[bool] = mapped_column(server_default=text('true'))
    revision: Mapped[int] = mapped_column(BigInteger, server_default='1')
    last_poll_at: Mapped[dt.datetime | None]
    scan_state: Mapped[Any | None] = mapped_column(JSONB)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class IngestSourceFile(Base):
    __tablename__ = 'ingest_source_files'
    __table_args__ = (
        check('status', in_list('status', INGEST_FILE_STATUSES)),
        Index(
            'ix_ingest_source_files_pending',
            'source_id',
            'enqueued_at',
            postgresql_where=text("status = 'pending'"),
        ),
        # ``errors_statement``: a source's failed files, newest first, keyset on (updated_at, file_key)
        Index(
            'ix_ingest_source_files_failed',
            'source_id',
            text('updated_at DESC'),
            'file_key',
            postgresql_where=text("status = 'failed'"),
        ),
        # the erasure runner's delete of a chunk's source files: the project's sources, then image_id
        Index('ix_ingest_source_files_image', 'source_id', 'image_id'),
    )

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('ingest_sources.id', ondelete='CASCADE'), primary_key=True
    )
    file_key: Mapped[str] = mapped_column(primary_key=True)
    status: Mapped[str]
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey('jobs.id', ondelete='SET NULL'))
    attempts: Mapped[int] = mapped_column(Integer, server_default='0')
    image_id: Mapped[str | None]
    error: Mapped[str | None]
    # Set by a transient failure (the engine or database was busy, the photo is awaiting its repair):
    # the claim skips the row until then and the attempt count did not move.
    retry_at: Mapped[dt.datetime | None]
    # Transient failures so far; at the cap the row is failed for good (``repo.mark_failed``).
    transient_attempts: Mapped[int] = mapped_column(Integer, server_default='0')
    enqueued_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class LabelOperation(Base):
    __tablename__ = 'label_operations'
    __table_args__ = (
        check('status', in_list('status', LABEL_OPERATION_STATUSES)),
        fk_index('label_operations', 'dataset_import_id', partial=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey('projects.id', ondelete='CASCADE'))
    kind: Mapped[str]
    status: Mapped[str]
    params: Mapped[Any] = mapped_column(JSONB)
    member_count: Mapped[int] = mapped_column(Integer, server_default='0')
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey('jobs.id', ondelete='SET NULL'))
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    created_by: Mapped[str]
    undone_at: Mapped[dt.datetime | None]
    dataset_import_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('dataset_imports.id', ondelete='SET NULL')
    )


# L-A1: GET {L}/operations, newest first
Index(
    'ix_label_operations_recent',
    LabelOperation.project_id,
    LabelOperation.created_at.desc(),
    LabelOperation.id.desc(),
)
# FX-G5 (0019e): the Activity count by library kind, answered from the index
Index('ix_label_operations_project_kind', LabelOperation.project_id, LabelOperation.kind)


class HoldoutFreeze(Base):
    __tablename__ = 'holdout_freezes'
    __table_args__ = (
        Index(
            'uq_holdout_current',
            'project_id',
            unique=True,
            postgresql_where=text('is_current'),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey('projects.id', ondelete='CASCADE'))
    is_current: Mapped[bool]
    source: Mapped[str]
    item_count: Mapped[int] = mapped_column(Integer)
    seed: Mapped[int | None] = mapped_column(BigInteger)
    snapshot_storage_key: Mapped[str | None]
    frozen_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    frozen_by: Mapped[str]
    near_dup_image_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('near_dup_runs.id', ondelete='SET NULL')
    )
    near_dup_item_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('near_dup_runs.id', ondelete='SET NULL')
    )
    moved_by_near_dup: Mapped[int] = mapped_column(Integer, server_default='0')


# revision 0055: the foreign keys a delete of the referenced row (a job, a project, a partition) looks
# up, each by its own index instead of a scan of this table
fk_index_on(CombineRun.target_project_id)
fk_index_on(DatasetUpload.extract_job_id, partial=True)
fk_index_on(DatasetUpload.project_id)
fk_index_on(IngestSourceFile.job_id, partial=True)
fk_index_on(CombineSource.source_project_id, partial=True)
fk_index_on(DatasetImport.undo_job_id, partial=True)
fk_index_on(DatasetImport.project_id)
fk_index_on(DatasetImport.upload_id, partial=True)
fk_index_on(HoldoutFreeze.near_dup_item_run_id, partial=True)
fk_index_on(HoldoutFreeze.project_id)
fk_index_on(HoldoutFreeze.near_dup_image_run_id, partial=True)
fk_index_on(LabelOperation.job_id, partial=True)
