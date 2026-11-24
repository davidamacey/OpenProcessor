"""Region text: reader runs (research plate text plan 09h 5.2).

The table holds codes and run bookkeeping only; a reading, and the vote over the frames of one
vehicle, are ``box_texts`` rows (``src.db.models.boxes``). The run carries a non-null ``project_id``
and repeats it in a unique key so a row cannot name a parent of another project. The policy is in
revision ``0007_region_text``; revision ``0020_library_advanced`` dropped the group tables.
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import ForeignKey, ForeignKeyConstraint, Index, Integer, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.types import EMPTY_OBJECT, NOW, UUIDV7, check, in_list


RUN_TRIGGERS = ('region_pass', 'reread', 'vote')


def _project_fk() -> ForeignKey:
    return ForeignKey('projects.id', ondelete='CASCADE')


class RegionTextRun(Base):
    """One reader configuration and pass. A configuration has at most one open ``region_pass``."""

    __tablename__ = 'region_text_runs'
    __table_args__ = (
        UniqueConstraint('id', 'project_id', name='uq_region_text_runs_id_project_id'),
        ForeignKeyConstraint(
            ['profile_config_id', 'profile_revision'],
            ['config_revisions.config_id', 'config_revisions.revision'],
            name='fk_region_text_runs_profile',
        ),
        check('trigger', in_list('trigger', RUN_TRIGGERS)),
        check('profile_pair', '(profile_config_id IS NULL) = (profile_revision IS NULL)'),
        Index('ix_region_text_runs_project', 'project_id', text('started_at DESC')),
        Index(
            'uq_region_text_runs_open_pass',
            'project_id',
            'reader',
            'reader_version',
            'profile_config_id',
            'profile_revision',
            unique=True,
            postgresql_where=text("trigger = 'region_pass' AND finished_at IS NULL"),
            postgresql_nulls_not_distinct=True,
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = mapped_column(_project_fk())
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey('jobs.id', ondelete='SET NULL'))
    trigger: Mapped[str]
    reader: Mapped[str]
    reader_version: Mapped[str]
    profile_config_id: Mapped[uuid.UUID | None]
    profile_revision: Mapped[int | None] = mapped_column(Integer)
    params: Mapped[Any] = mapped_column(JSONB, server_default=EMPTY_OBJECT)
    counts: Mapped[Any] = mapped_column(JSONB, server_default=EMPTY_OBJECT)
    started_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    finished_at: Mapped[dt.datetime | None]
    created_by: Mapped[str]
