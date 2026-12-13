"""The tables of revision 0034: where a library is copied to (``backup_targets``) and what each copy did
(``backup_runs``).

Both are deployment-wide: no ``project_id`` and no row-level-security policy, in the pattern of
``queue_controls``; the application role reaches them through the bootstrap's grant on every table of
the schema. Neither holds a photo, so neither is in the erasure catalogue. The defaults are the ones of ``backup_policy.py`` of this package and the closed lists the ones of ``values.py``,
both frozen as v0.7.0 had them.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, Table, ck, closed_set, pk, uq
from src.db.migrations.schema_0034 import backup_policy as policy
from src.db.migrations.schema_0034.values import (
    BACKUP_RUN_KINDS,
    BACKUP_RUN_STATUSES,
    BACKUP_TARGET_KINDS,
    CREDENTIALS_IN_REPOSITORY,
)


def _bool(value: bool) -> str:
    return 'true' if value else 'false'


BACKUP_TARGETS = Table(
    'backup_targets',
    (
        f'target_key bigint {IDENTITY}',
        'target_id uuid NOT NULL DEFAULT gen_random_uuid()',
        'name text NOT NULL',
        'kind text NOT NULL',
        'repository text NOT NULL',
        f'enabled boolean NOT NULL DEFAULT {_bool(policy.DEFAULT_ENABLED)}',
        f"time_zone text NOT NULL DEFAULT '{policy.DEFAULT_TIME_ZONE}'",
        f'schedule_hour smallint NOT NULL DEFAULT {policy.DEFAULT_SCHEDULE_HOUR}',
        f'every_hours smallint NOT NULL DEFAULT {policy.DEFAULT_EVERY_HOURS}',
        f'keep_daily smallint NOT NULL DEFAULT {policy.DEFAULT_KEEP_DAILY}',
        f'keep_weekly smallint NOT NULL DEFAULT {policy.DEFAULT_KEEP_WEEKLY}',
        f'keep_monthly smallint NOT NULL DEFAULT {policy.DEFAULT_KEEP_MONTHLY}',
        f'include_originals boolean NOT NULL DEFAULT {_bool(policy.DEFAULT_INCLUDE_ORIGINALS)}',
        f'include_state_files boolean NOT NULL DEFAULT {_bool(policy.DEFAULT_INCLUDE_STATE_FILES)}',
        f'include_promoted_models boolean NOT NULL DEFAULT {_bool(policy.DEFAULT_INCLUDE_PROMOTED_MODELS)}',
        f'include_install_files boolean NOT NULL DEFAULT {_bool(policy.DEFAULT_INCLUDE_INSTALL_FILES)}',
        "include_sources text[] NOT NULL DEFAULT '{}'",
        f'verify_every_days smallint NOT NULL DEFAULT {policy.DEFAULT_VERIFY_EVERY_DAYS}',
        f'check_next_group smallint NOT NULL DEFAULT {policy.DEFAULT_CHECK_NEXT_GROUP}',
        f'check_groups smallint NOT NULL DEFAULT {policy.DEFAULT_CHECK_GROUPS}',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('target_key'),
        uq('uq_backup_targets_target_id', 'target_id'),
        uq('uq_backup_targets_name', 'name'),
        ck('name_format', f"name ~ '{policy.TARGET_NAME_PATTERN}'"),
        ck('kind', closed_set('kind', BACKUP_TARGET_KINDS)),
        ck('repository_no_credentials', f"repository !~ '{CREDENTIALS_IN_REPOSITORY}'"),
        ck(
            'schedule_hour',
            f'schedule_hour BETWEEN {policy.SCHEDULE_HOUR_MIN} AND {policy.SCHEDULE_HOUR_MAX}',
        ),
        ck(
            'every_hours',
            f'every_hours BETWEEN {policy.EVERY_HOURS_MIN} AND {policy.EVERY_HOURS_MAX}',
        ),
        ck('keep_daily', f'keep_daily BETWEEN {policy.KEEP_MIN} AND {policy.KEEP_MAX}'),
        ck('keep_weekly', f'keep_weekly BETWEEN {policy.KEEP_MIN} AND {policy.KEEP_MAX}'),
        ck('keep_monthly', f'keep_monthly BETWEEN {policy.KEEP_MIN} AND {policy.KEEP_MAX}'),
        ck(
            'verify_every_days',
            'verify_every_days BETWEEN '
            f'{policy.VERIFY_EVERY_DAYS_MIN} AND {policy.VERIFY_EVERY_DAYS_MAX}',
        ),
        # ``--read-data-subset=n/t`` needs 1 <= n <= t
        ck('check_group', 'check_groups >= 1 AND check_next_group BETWEEN 1 AND check_groups'),
    ),
)

BACKUP_RUNS = Table(
    'backup_runs',
    (
        f'run_key bigint {IDENTITY}',
        'run_id uuid NOT NULL',
        'target_key bigint NOT NULL -> backup_targets(target_key) CASCADE',
        'job_id uuid NULL -> jobs(id) SET NULL',
        'kind text NOT NULL',
        'status text NOT NULL',
        'started_at timestamptz NOT NULL DEFAULT now()',
        'finished_at timestamptz NULL',
        'db_snapshot text NULL',
        "files_snapshots text[] NOT NULL DEFAULT '{}'",
        'schema_revision text NULL',
        'manifest jsonb NULL',
        'bytes_added bigint NULL',
        'error_code text NULL',
        'verified_at timestamptz NULL',
        'verify jsonb NULL',
        'forgotten_at timestamptz NULL',
        'detail jsonb NULL',
    ),
    (
        pk('run_key'),
        uq('uq_backup_runs_run_id', 'run_id'),
        ck('kind', closed_set('kind', BACKUP_RUN_KINDS)),
        ck('status', closed_set('status', BACKUP_RUN_STATUSES)),
    ),
)

TABLES: tuple[Table, ...] = (BACKUP_TARGETS, BACKUP_RUNS)
