"""Exact content keys, near-duplicate runs, groups, members, edges and pending rows.

A member is an integer key (15a section 2.3): ``photos.photo_key`` at the image level,
``items.item_key`` at the item level. A duplicate verdict is a claim, so there is no decisions table
since ``0015_near_dup_cutover``.

Research near-duplicates plan (09d section 5.1) with the changes of 02d section 3: groups and
members carry a denormalized ``project_id`` copied from their run by a trigger (so their policy is
the direct form, not an ``EXISTS`` per row), and the profile reference is the composite key with
NO ACTION. Every row has a project (``0019h_drop_core_globals``). The policies and the trigger are in
revision ``0003_near_duplicates``.
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.storage_common import fk_index, fk_index_on
from src.db.types import NOW, UUIDV7, check, in_list
from src.domain import near_dup as vocab


def _project_fk(*, name: str | None = None) -> ForeignKey:
    return ForeignKey('projects.id', ondelete='CASCADE', name=name)


class NearDupRun(Base):
    __tablename__ = 'near_dup_runs'
    __table_args__ = (
        UniqueConstraint('id', 'project_id', name='uq_near_dup_runs_id_project_id'),
        ForeignKeyConstraint(
            ['profile_config_id', 'profile_revision'],
            ['config_revisions.config_id', 'config_revisions.revision'],
            name='fk_near_dup_runs_profile',
        ),
        check('level', in_list('level', vocab.LEVELS)),
        check('mode', in_list('mode', vocab.RUN_MODES)),
        check('status', in_list('status', vocab.RUN_STATUSES)),
        check('has_profile', 'profile_config_id IS NOT NULL'),
        check('profile_pair', '(profile_config_id IS NULL) = (profile_revision IS NULL)'),
        check('building_unfinished', "(status = 'building') = (finished_at IS NULL)"),
        Index(
            'uq_near_dup_runs_current',
            'project_id',
            'level',
            unique=True,
            postgresql_where=text("status = 'current'"),
            postgresql_nulls_not_distinct=True,
        ),
        Index(
            'uq_near_dup_runs_building',
            'project_id',
            'level',
            unique=True,
            postgresql_where=text("status = 'building'"),
            postgresql_nulls_not_distinct=True,
        ),
        Index('ix_near_dup_runs_recent', 'project_id', 'level', text('started_at DESC')),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = mapped_column(_project_fk())
    level: Mapped[str]
    mode: Mapped[str]
    status: Mapped[str]
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey('jobs.id', ondelete='SET NULL'))
    parent_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('near_dup_runs.id', ondelete='SET NULL', name='fk_near_dup_runs_parent_run')
    )
    profile_config_id: Mapped[uuid.UUID | None]
    profile_revision: Mapped[int | None] = mapped_column(Integer)
    params: Mapped[Any] = mapped_column(JSONB)
    space: Mapped[str]
    algorithm_version: Mapped[str]
    members_scored: Mapped[int] = mapped_column(Integer, server_default='0')
    dedup_groups: Mapped[int] = mapped_column(Integer, server_default='0')
    leak_groups: Mapped[int] = mapped_column(Integer, server_default='0')
    grouped_members: Mapped[int] = mapped_column(Integer, server_default='0')
    largest_group: Mapped[int] = mapped_column(Integer, server_default='0')
    oversized_split: Mapped[int] = mapped_column(Integer, server_default='0')
    holdout_absorbed: Mapped[int] = mapped_column(Integer, server_default='0')
    started_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    finished_at: Mapped[dt.datetime | None]
    summaries_named_at: Mapped[dt.datetime | None]
    """Set while the run is ``building``: from then on writers emit duplicate-group deltas (15b 6.7)."""


STACK_REASONS = ('near_copy', 'edited_copy', 'raw_pair')
"""Why a library stack exists: near copies of one shot, an edit stacked with its unedited original, or a RAW file and
its JPEG of one shot."""


class NearDupGroup(Base):
    __tablename__ = 'near_dup_groups'
    __table_args__ = (
        UniqueConstraint('id', 'project_id', name='uq_near_dup_groups_id_project_id'),
        ForeignKeyConstraint(
            ['run_id', 'project_id'],
            ['near_dup_runs.id', 'near_dup_runs.project_id'],
            ondelete='CASCADE',
            name='fk_near_dup_groups_run_project',
        ),
        check('purpose', in_list('purpose', vocab.PURPOSES)),
        check('reason', in_list('reason', STACK_REASONS)),
        check('size', 'member_count >= 2'),
        Index(
            'ix_near_dup_groups_run', 'run_id', 'purpose', text('member_count DESC'), 'lineage_id'
        ),
        Index('ix_near_dup_groups_lineage', 'lineage_id'),
        fk_index('near_dup_groups', 'auto_top_key', partial=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey('near_dup_runs.id', ondelete='CASCADE'))
    project_id: Mapped[uuid.UUID]
    purpose: Mapped[str]
    lineage_id: Mapped[uuid.UUID]
    representative_id: Mapped[int] = mapped_column(BigInteger)
    member_count: Mapped[int] = mapped_column(Integer)
    min_edge_cosine: Mapped[float] = mapped_column(REAL)
    min_cosine_to_rep: Mapped[float] = mapped_column(REAL)
    has_holdout: Mapped[bool] = mapped_column(Boolean, server_default='false')
    auto_top_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='SET NULL')
    )
    """The automatic top of the group, written by the stack ranking job after each run; NULL until
    ranked."""
    reason: Mapped[str] = mapped_column(server_default='near_copy')


class NearDupMember(Base):
    __tablename__ = 'near_dup_members'
    __table_args__ = (
        ForeignKeyConstraint(
            ['run_id', 'project_id'],
            ['near_dup_runs.id', 'near_dup_runs.project_id'],
            ondelete='CASCADE',
            name='fk_near_dup_members_run_project',
        ),
        check('purpose', in_list('purpose', vocab.PURPOSES)),
        Index('ix_near_dup_members_group', 'group_id'),
        Index(
            'uq_near_dup_members_rep',
            'group_id',
            unique=True,
            postgresql_where=text('is_representative'),
        ),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('near_dup_runs.id', ondelete='CASCADE'), primary_key=True
    )
    purpose: Mapped[str] = mapped_column(primary_key=True)
    member_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    project_id: Mapped[uuid.UUID]
    group_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('near_dup_groups.id', ondelete='CASCADE')
    )
    is_representative: Mapped[bool] = mapped_column(Boolean)
    cosine_to_rep: Mapped[float] = mapped_column(REAL)


class NearDupEdge(Base):
    __tablename__ = 'near_dup_edges'
    __table_args__ = (
        UniqueConstraint(
            'project_id',
            'level',
            'space',
            'kind',
            'a_id',
            'b_id',
            name='uq_near_dup_edges_pair',
            postgresql_nulls_not_distinct=True,
        ),
        check('level', in_list('level', vocab.LEVELS)),
        check('kind', in_list('kind', vocab.EDGE_KINDS)),
        check('ordered', 'a_id < b_id'),
        Index('ix_near_dup_edges_b', 'project_id', 'level', 'space', 'b_id'),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(_project_fk())
    level: Mapped[str]
    space: Mapped[str]
    a_id: Mapped[int] = mapped_column(BigInteger)
    b_id: Mapped[int] = mapped_column(BigInteger)
    kind: Mapped[str]
    score: Mapped[float] = mapped_column(REAL)
    computed_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class NearDupPending(Base):
    __tablename__ = 'near_dup_pending'
    __table_args__ = (
        UniqueConstraint(
            'project_id',
            'level',
            'member_id',
            name='uq_near_dup_pending_member',
            postgresql_nulls_not_distinct=True,
        ),
        check('level', in_list('level', vocab.LEVELS)),
        check('reason', in_list('reason', vocab.PENDING_REASONS)),
        Index('ix_near_dup_pending_age', 'project_id', 'level', 'enqueued_at'),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(_project_fk())
    level: Mapped[str]
    member_id: Mapped[int] = mapped_column(BigInteger)
    reason: Mapped[str]
    enqueued_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    claimed_by_job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('jobs.id', ondelete='SET NULL')
    )


class HoldoutNearDupMove(Base):
    __tablename__ = 'holdout_near_dup_moves'
    __table_args__ = (
        UniqueConstraint('project_id', 'item_id', name='uq_holdout_near_dup_moves_item'),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(_project_fk())
    item_id: Mapped[int] = mapped_column(BigInteger)
    anchor_item_id: Mapped[int] = mapped_column(BigInteger)
    group_id: Mapped[uuid.UUID | None]
    freeze_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('holdout_freezes.id', ondelete='CASCADE')
    )
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('near_dup_runs.id', ondelete='SET NULL')
    )
    moved_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


# revision 0055: the foreign keys a delete of the referenced row (a job, a project, a partition) looks
# up, each by its own index instead of a scan of this table
fk_index_on(NearDupPending.claimed_by_job_id, partial=True)
fk_index_on(NearDupRun.profile_config_id, partial=True)
fk_index_on(NearDupRun.parent_run_id, partial=True)
fk_index_on(NearDupRun.job_id, partial=True)
fk_index_on(HoldoutNearDupMove.freeze_id, partial=True)
fk_index_on(HoldoutNearDupMove.run_id, partial=True)
