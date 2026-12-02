"""The tables of the backup chapter (chapter 11): the places a library is copied to and what each copy did.

Created by ``0034_library_backup``. Both are deployment-wide, like ``queue_controls``: one backup holds every
library of the install, so there is no ``project_id`` and no row-level-security policy, and neither holds a
photo (so neither is in the erasure catalogue). Inside, rows join by their integer key; ``target_id`` and
``run_id`` are the ids the wire shows. The docstring of each class names the statement its indexes serve.
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    ForeignKey,
    Identity,
    Index,
    SmallInteger,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import fk_index
from src.db.types import EMPTY_ARRAY, NOW, check, in_list
from src.domain import backup_policy as policy


BACKUP_TARGET_KINDS = ('local', 's3', 'rest')
BACKUP_RUN_KINDS = ('backup', 'verify', 'prune', 'restore', 'restore_undo', 'restore_discard')
BACKUP_RUN_STATUSES = ('running', 'succeeded', 'failed', 'partial')

CREDENTIALS_IN_REPOSITORY = r'^(rest|s3):([a-z][a-z0-9+.-]*://)?[^/]*@'
"""A restic repository string of a ``rest`` or ``s3`` target with user information in its authority
(``rest:https://user:password@host/path``). A credential never sits in a row: it is read from a file."""


def _true(value: bool) -> Any:
    return text('true' if value else 'false')


class BackupTarget(Base):
    """A place the library is copied to, with its schedule, retention and what it includes. T1 reads every
    target (a handful of rows) by the primary key ``target_key``; a target is found from the wire by the
    unique ``target_id`` and from the secrets folder by the unique ``name``."""

    __tablename__ = 'backup_targets'
    __table_args__ = (
        UniqueConstraint('target_id', name='uq_backup_targets_target_id'),
        UniqueConstraint('name', name='uq_backup_targets_name'),
        check('name_format', f"name ~ '{policy.TARGET_NAME_PATTERN}'"),
        check('kind', in_list('kind', BACKUP_TARGET_KINDS)),
        check('repository_no_credentials', f"repository !~ '{CREDENTIALS_IN_REPOSITORY}'"),
        check(
            'schedule_hour',
            f'schedule_hour BETWEEN {policy.SCHEDULE_HOUR_MIN} AND {policy.SCHEDULE_HOUR_MAX}',
        ),
        check(
            'every_hours',
            f'every_hours BETWEEN {policy.EVERY_HOURS_MIN} AND {policy.EVERY_HOURS_MAX}',
        ),
        check('keep_daily', f'keep_daily BETWEEN {policy.KEEP_MIN} AND {policy.KEEP_MAX}'),
        check('keep_weekly', f'keep_weekly BETWEEN {policy.KEEP_MIN} AND {policy.KEEP_MAX}'),
        check('keep_monthly', f'keep_monthly BETWEEN {policy.KEEP_MIN} AND {policy.KEEP_MAX}'),
        check(
            'verify_every_days',
            'verify_every_days BETWEEN '
            f'{policy.VERIFY_EVERY_DAYS_MIN} AND {policy.VERIFY_EVERY_DAYS_MAX}',
        ),
        check('check_group', 'check_groups >= 1 AND check_next_group BETWEEN 1 AND check_groups'),
    )

    target_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    target_id: Mapped[uuid.UUID] = mapped_column(server_default=text('gen_random_uuid()'))
    name: Mapped[str]
    kind: Mapped[str]
    repository: Mapped[str]
    enabled: Mapped[bool] = mapped_column(server_default=_true(policy.DEFAULT_ENABLED))
    time_zone: Mapped[str] = mapped_column(server_default=policy.DEFAULT_TIME_ZONE)
    schedule_hour: Mapped[int] = mapped_column(
        SmallInteger, server_default=text(str(policy.DEFAULT_SCHEDULE_HOUR))
    )
    every_hours: Mapped[int] = mapped_column(
        SmallInteger, server_default=text(str(policy.DEFAULT_EVERY_HOURS))
    )
    keep_daily: Mapped[int] = mapped_column(
        SmallInteger, server_default=text(str(policy.DEFAULT_KEEP_DAILY))
    )
    keep_weekly: Mapped[int] = mapped_column(
        SmallInteger, server_default=text(str(policy.DEFAULT_KEEP_WEEKLY))
    )
    keep_monthly: Mapped[int] = mapped_column(
        SmallInteger, server_default=text(str(policy.DEFAULT_KEEP_MONTHLY))
    )
    include_originals: Mapped[bool] = mapped_column(
        server_default=_true(policy.DEFAULT_INCLUDE_ORIGINALS)
    )
    include_state_files: Mapped[bool] = mapped_column(
        server_default=_true(policy.DEFAULT_INCLUDE_STATE_FILES)
    )
    include_promoted_models: Mapped[bool] = mapped_column(
        server_default=_true(policy.DEFAULT_INCLUDE_PROMOTED_MODELS)
    )
    include_install_files: Mapped[bool] = mapped_column(
        server_default=_true(policy.DEFAULT_INCLUDE_INSTALL_FILES)
    )
    include_sources: Mapped[list[str]] = mapped_column(ARRAY(Text()), server_default=EMPTY_ARRAY)
    verify_every_days: Mapped[int] = mapped_column(
        SmallInteger, server_default=text(str(policy.DEFAULT_VERIFY_EVERY_DAYS))
    )
    check_next_group: Mapped[int] = mapped_column(
        SmallInteger, server_default=text(str(policy.DEFAULT_CHECK_NEXT_GROUP))
    )
    check_groups: Mapped[int] = mapped_column(
        SmallInteger, server_default=text(str(policy.DEFAULT_CHECK_GROUPS))
    )
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class BackupRun(Base):
    """One thing a target did: a backup, a verify, a prune or a restore step. R1 lists a target's runs newest
    first (``ix_backup_runs_target``); R2 lists its restore points, the successful backups retention has
    not removed (``ix_backup_runs_points``); R3 reads the newest verified run (``ix_backup_runs_verified``);
    R4 is the reconcile upsert by snapshot (``uq_backup_runs_snapshot``). The repository is the truth of
    which restore points exist; this table is its served index."""

    __tablename__ = 'backup_runs'
    __table_args__ = (
        UniqueConstraint('run_id', name='uq_backup_runs_run_id'),
        check('kind', in_list('kind', BACKUP_RUN_KINDS)),
        check('status', in_list('status', BACKUP_RUN_STATUSES)),
        Index('ix_backup_runs_target', 'target_key', text('run_key DESC')),
        Index(
            'ix_backup_runs_points',
            'target_key',
            text('run_key DESC'),
            postgresql_where=text(
                "kind = 'backup' AND status IN ('succeeded', 'partial') AND forgotten_at IS NULL"
            ),
        ),
        Index(
            'ix_backup_runs_verified',
            'target_key',
            text('verified_at DESC'),
            postgresql_where=text('verified_at IS NOT NULL'),
        ),
        Index(
            'uq_backup_runs_snapshot',
            'target_key',
            'db_snapshot',
            unique=True,
            postgresql_where=text('db_snapshot IS NOT NULL'),
        ),
        fk_index('backup_runs', 'job_id', partial=True),
    )

    run_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    run_id: Mapped[uuid.UUID]
    target_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('backup_targets.target_key', ondelete='CASCADE')
    )
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey('jobs.id', ondelete='SET NULL'))
    kind: Mapped[str]
    status: Mapped[str]
    started_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    finished_at: Mapped[dt.datetime | None]
    db_snapshot: Mapped[str | None]
    files_snapshots: Mapped[list[str]] = mapped_column(ARRAY(Text()), server_default=EMPTY_ARRAY)
    schema_revision: Mapped[str | None]
    manifest: Mapped[Any | None] = mapped_column(JSONB)
    bytes_added: Mapped[int | None] = mapped_column(BigInteger)
    error_code: Mapped[str | None]
    verified_at: Mapped[dt.datetime | None]
    verify: Mapped[Any | None] = mapped_column(JSONB)
    forgotten_at: Mapped[dt.datetime | None]
    detail: Mapped[Any | None] = mapped_column(JSONB)
