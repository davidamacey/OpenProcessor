"""The statements of revision 0098: the table and the columns no code reads or writes, and how to put them back.

Each name was searched in every tracked file outside the migrations, the models and the schema dump (``src``,
``engine``, ``scripts``, ``frontend``, ``phone``) and found nowhere; no view, function, trigger or index of the
schema dump names a column here except the foreign key and partial index of ``model_engines.build_job_id``, which
the drop takes with it. Written out here, not read from the models, so the revision never changes after release.
"""

from __future__ import annotations

from typing import Final


LOCK_TIMEOUT: Final = '60s'

TABLE: Final = 'upgrade_runs'
"""The steps of the upgrade from 0.6.0 (revision 0001); that upgrade path is gone and upgrades start from 0.7.0."""

# (table, column, its definition as revision 0001, 0002 or 0010 made it)
COLUMNS: Final[tuple[tuple[str, str, str], ...]] = (
    ('model_engines', 'engine_sha256', 'text NULL'),
    ('model_engines', 'cuda_graphs', 'boolean NOT NULL DEFAULT false'),
    ('model_engines', 'parity_ref', 'text NULL'),
    ('model_engines', 'parity_report_key', 'text NULL'),
    ('model_engines', 'engine_storage_key', 'text NULL'),
    ('model_engines', 'build_job_id', 'uuid NULL'),
    ('gpu_devices', 'cuda_index', 'integer NULL'),
    ('cluster_partitions', 'peak_vram_mb', 'integer NULL'),
    ('near_dup_runs', 'summaries_named_at', 'timestamptz NULL'),
    ('claims', 'subject_key_hint', 'bigint NULL'),
)

BUILD_JOB_FK: Final = 'fk_model_engines_build_job_id_jobs'
BUILD_JOB_INDEX: Final = 'ix_model_engines_build_job_id'


def _tables() -> tuple[str, ...]:
    return tuple(dict.fromkeys(table for table, _, _ in COLUMNS))


def drop_columns() -> tuple[str, ...]:
    """One ``ALTER TABLE`` per table, so each table is locked once; ``DROP COLUMN`` rewrites no rows."""
    return tuple(
        f'ALTER TABLE {table} '
        + ', '.join(f'DROP COLUMN IF EXISTS {column}' for t, column, _ in COLUMNS if t == table)
        for table in _tables()
    )


def add_columns() -> tuple[str, ...]:
    return tuple(
        f'ALTER TABLE {table} '
        + ', '.join(
            f'ADD COLUMN IF NOT EXISTS {column} {definition}'
            for t, column, definition in COLUMNS
            if t == table
        )
        for table in _tables()
    )


RESTORE_BUILD_JOB: Final[tuple[str, ...]] = (
    (
        f'ALTER TABLE model_engines ADD CONSTRAINT {BUILD_JOB_FK} '
        'FOREIGN KEY (build_job_id) REFERENCES jobs(id) ON DELETE SET NULL'
    ),
    (
        f'CREATE INDEX IF NOT EXISTS {BUILD_JOB_INDEX} ON model_engines (build_job_id) '
        'WHERE build_job_id IS NOT NULL'
    ),
)

CREATE_TABLE: Final = (
    'CREATE TABLE IF NOT EXISTS upgrade_runs ('
    'id uuid DEFAULT uuidv7() NOT NULL, '
    'from_version text NOT NULL, '
    'to_version text NOT NULL, '
    'step text NOT NULL, '
    'status text NOT NULL, '
    'source_fingerprint text NOT NULL, '
    'report jsonb, '
    'started_at timestamp with time zone DEFAULT now() NOT NULL, '
    'finished_at timestamp with time zone, '
    "CONSTRAINT ck_upgrade_runs_status CHECK (status IN ('running', 'completed', 'failed')), "
    "CONSTRAINT ck_upgrade_runs_step CHECK (step IN ('export_bundle', 'load', 'verify', 'delete_sources')), "
    'CONSTRAINT pk_upgrade_runs PRIMARY KEY (id))'
)
"""The table as revision 0001 made it (the v0.7.0 schema dump, ``tests/db/released_schemas/v0.7.0.sql``)."""

CREATE_INDEX: Final = (
    'CREATE UNIQUE INDEX IF NOT EXISTS uq_upgrade_step_done ON upgrade_runs (from_version, step) '
    "WHERE status = 'completed'"
)
