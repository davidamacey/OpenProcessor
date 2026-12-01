"""The indexes of revision 0034 and the statement of chapter 11's interface that reads each.

Both tables are new, so each index is built in the revision's transaction (PostgreSQL 18 CREATE INDEX).
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import foreign_key_index_sql


INDEXES: tuple[str, ...] = (
    # R1: a target's runs, newest first, by keyset on run_key (also the foreign-key index of target_key)
    'CREATE INDEX ix_backup_runs_target ON backup_runs (target_key, run_key DESC)',
    # R2: a target's restore points, the succeeded or partial backups retention has not removed
    (
        'CREATE INDEX ix_backup_runs_points ON backup_runs (target_key, run_key DESC) '
        "WHERE kind = 'backup' AND status IN ('succeeded', 'partial') AND forgotten_at IS NULL"
    ),
    # R3: the newest verified run of a target
    (
        'CREATE INDEX ix_backup_runs_verified ON backup_runs (target_key, verified_at DESC) '
        'WHERE verified_at IS NOT NULL'
    ),
    # R4: the reconcile upsert by snapshot id
    (
        'CREATE UNIQUE INDEX uq_backup_runs_snapshot ON backup_runs (target_key, db_snapshot) '
        'WHERE db_snapshot IS NOT NULL'
    ),
    # the SET NULL of a deleted job; no statement reads it
    foreign_key_index_sql('backup_runs', 'job_id', partial=True),
)
