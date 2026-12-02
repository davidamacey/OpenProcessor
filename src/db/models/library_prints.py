"""The tables of prints and books (chapter 12): a print document, the photos it holds and its output files.

Created by ``0035_prints_books``. Inside, rows join by their integer key; a ``uuid`` column is the wire id of
a row addressed from outside and is unique with the project. Every table carries ``project_id`` and the
forced row-level-security policy of ``schema_0010``. The pattern is the slideshow's (``Render`` and
``RenderMember`` of ``library_advanced``): a document is one row, its photos are member rows that cascade away
when a photo is erased (a document with fewer member rows than ``n_photos`` is stale), and an output is one
file made from one revision of the document. A foreign key that no key leads with has its own index named
``ix_<table>_<column>`` (partial when the column may be null). The docstring of each class names the
statements its indexes serve (INTERFACE section 4 of chapter 12).
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import BigInteger, ForeignKey, Identity, Index, Integer, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import fk_index, project_column
from src.db.types import NOW, UUIDV7, check, in_list


PRINT_KINDS = ('book', 'calendar', 'prints', 'collage', 'contact_sheet')
PRINT_SOURCE_KINDS = ('memory', 'album', 'range', 'selection')
PRINT_STATES = ('laying_out', 'draft', 'failed')
PRINT_OUTPUT_MEDIA = ('pdf', 'zip')
PRINT_OUTPUT_STATUSES = ('queued', 'running', 'done', 'failed')


class PrintDocument(Base):
    """A book, calendar, set of prints, collage or contact sheet: its source, its profile and its stored
    ``layout`` (``print_layout/1``). ``source_entity_key`` is the memory or album it was made from and is
    nulled when that entity is deleted."""

    __tablename__ = 'print_documents'
    __table_args__ = (
        UniqueConstraint('project_id', 'print_id', name='uq_print_documents_print_id'),
        Index('ix_print_documents_recent', 'project_id', text('print_key DESC')),
        fk_index('print_documents', 'source_entity_key', partial=True),
        fk_index('print_documents', 'job_id', partial=True),
        check('kind', in_list('kind', PRINT_KINDS)),
        check('source_kind', in_list('source_kind', PRINT_SOURCE_KINDS)),
        check('state', in_list('state', PRINT_STATES)),
    )

    print_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    print_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    kind: Mapped[str]
    title: Mapped[str]
    source_kind: Mapped[str]
    source_entity_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='SET NULL')
    )
    source_body: Mapped[Any] = mapped_column(JSONB)
    profile_id: Mapped[str]
    page_size_id: Mapped[str]
    options: Mapped[Any] = mapped_column(JSONB)
    layout: Mapped[Any] = mapped_column(JSONB)
    revision: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    state: Mapped[str]
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey('jobs.id', ondelete='SET NULL'))
    n_photos: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class PrintMember(Base):
    """A photo a document holds; an erased photo cascades its row away, so a document with fewer rows than
    ``print_documents.n_photos`` is stale. The primary key serves P3, the members of a document;
    ``ix_print_members_photo`` serves P4, the documents that hold any of a set of photos."""

    __tablename__ = 'print_members'
    __table_args__ = (
        fk_index('print_members', 'project_id'),
        Index('ix_print_members_photo', 'photo_key'),
    )

    print_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('print_documents.print_key', ondelete='CASCADE'), primary_key=True
    )
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()


class PrintOutput(Base):
    """One file made from one revision of a document (a PDF, or a zip of JPEGs). ``report`` holds counts,
    levels, page ids and slot ids only, never a file name or a caption, so an erased photo leaves nothing in
    it. ``output_key_store`` is the key of the file in the store; ``file_deleted_at`` is set when the sweep
    removed the file. ``ix_print_outputs_document`` serves P5, the newest output of a document;
    ``ix_print_outputs_file`` serves P6, the sweep's walk over the done outputs that still have a file."""

    __tablename__ = 'print_outputs'
    __table_args__ = (
        UniqueConstraint('project_id', 'output_id', name='uq_print_outputs_output_id'),
        Index('ix_print_outputs_document', 'print_key', text('output_key DESC')),
        Index(
            'ix_print_outputs_file',
            'project_id',
            'output_key',
            postgresql_where=text("status = 'done' AND file_deleted_at IS NULL"),
        ),
        check('media', in_list('media', PRINT_OUTPUT_MEDIA)),
        check('status', in_list('status', PRINT_OUTPUT_STATUSES)),
    )

    output_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    output_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    print_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('print_documents.print_key', ondelete='CASCADE')
    )
    layout_revision: Mapped[int] = mapped_column(Integer)
    media: Mapped[str]
    status: Mapped[str]
    job_id: Mapped[uuid.UUID | None]
    output_key_store: Mapped[str | None]
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    page_count: Mapped[int | None] = mapped_column(Integer)
    report: Mapped[Any | None] = mapped_column(JSONB)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    file_deleted_at: Mapped[dt.datetime | None]
