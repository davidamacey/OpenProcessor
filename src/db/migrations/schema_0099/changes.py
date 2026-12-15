"""The statements of revision 0099: the research schema no feature was built on, and how to put it back.

Each table and column was named by no code outside the migrations, the models and the schema dump once the code
paths that only served them were deleted in the same change (plan 24 card Q6, the coordinator's decision of the
drop list). The definitions to restore are those of the schema at revision 0098
(``src/db/models/`` and the revisions up to ``0098``), written out here, not read from the models, so the revision never
changes after release.
"""

from __future__ import annotations

from typing import Final


LOCK_TIMEOUT: Final = '60s'

TABLES: Final = ('cluster_calibrations', 'cluster_backend_validations', 'embedding_evaluation_runs')
"""Assignment bands nothing fitted, the GPU agreement gate never built, the evaluation job never built."""

FUNCTION: Final = 'cluster_calibrations_immutable()'
"""The trigger function of ``cluster_calibrations``; ``DROP TABLE`` takes the trigger, not the function."""

# (table, column, its definition as the schema dump has it); cluster_partitions.calibration_id goes first, since its
# key references cluster_calibrations
COLUMNS: Final[tuple[tuple[str, str, str], ...]] = (
    ('cluster_partitions', 'calibration_id', 'uuid NULL'),
    ('cluster_partitions', 'n_review', 'integer NULL'),
    ('cluster_partitions', 'n_unassigned', 'integer NULL'),
    # every row a run or a placement wrote is 'assigned'; the default is taken off again below
    ('cluster_memberships', 'state', "text NOT NULL DEFAULT 'assigned'"),
    ('cluster_identities', 'name_source', 'text NULL'),
    ('cluster_identities', 'anchored_at', 'timestamp with time zone NULL'),
    ('cluster_identities', 'anchored_by', 'text NULL'),
    ('cluster_identities', 'promoted_class_id', 'integer NULL'),
    ('assist_loop_runs', 'preset_config_id', 'uuid NULL'),
    ('assist_loop_runs', 'preset_revision', 'integer NULL'),
    ('config_activation_events', 'by_user_key', 'bigint NULL'),
)


def _tables_of_columns() -> tuple[str, ...]:
    return tuple(dict.fromkeys(table for table, _, _ in COLUMNS))


def drop_columns() -> tuple[str, ...]:
    """One ``ALTER TABLE`` per table, so each table is locked once; ``DROP COLUMN`` rewrites no rows and takes the
    indexes, checks and foreign keys that involve the column with it."""
    return tuple(
        f'ALTER TABLE {table} '
        + ', '.join(f'DROP COLUMN IF EXISTS {column}' for t, column, _ in COLUMNS if t == table)
        for table in _tables_of_columns()
    )


def add_columns() -> tuple[str, ...]:
    return tuple(
        f'ALTER TABLE {table} '
        + ', '.join(
            f'ADD COLUMN IF NOT EXISTS {column} {definition}'
            for t, column, definition in COLUMNS
            if t == table
        )
        for table in _tables_of_columns()
    )


_PROJECT_POLICY: Final = (
    '((SELECT op_scope_is_deployment()) OR (project_id = (SELECT op_scope_project())))'
)


def _protected(table: str) -> tuple[str, ...]:
    """Row-level security as every project table has it: enabled, forced, one policy by the bound scope."""
    return (
        f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY',
        f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY',
        f'CREATE POLICY p_{table}_project ON {table} USING {_PROJECT_POLICY} WITH CHECK {_PROJECT_POLICY}',
    )


CREATE_FUNCTION: Final = (
    'CREATE OR REPLACE FUNCTION cluster_calibrations_immutable() RETURNS trigger '
    "LANGUAGE plpgsql SECURITY DEFINER SET search_path TO 'public', 'pg_temp' AS $$\n"
    '      BEGIN\n'
    "        IF TG_OP = 'DELETE' AND OLD.project_id IS NOT NULL AND (\n"
    '             NOT EXISTS (SELECT 1 FROM projects p WHERE p.id = OLD.project_id)\n'
    '             OR op_project_delete_allows(OLD.project_id)) THEN\n'
    '          RETURN OLD;\n'
    '        END IF;\n'
    "        RAISE EXCEPTION 'cluster_calibration_immutable: a calibration is never changed or deleted'\n"
    "          USING ERRCODE = 'integrity_constraint_violation';\n"
    '      END $$'
)

RESTORE_CALIBRATIONS: Final[tuple[str, ...]] = (
    CREATE_FUNCTION,
    (
        'CREATE TABLE IF NOT EXISTS cluster_calibrations ('
        'id uuid DEFAULT uuidv7() NOT NULL, '
        'project_id uuid NOT NULL, '
        'target text NOT NULL, '
        'level text NOT NULL, '
        'embedding_field text NOT NULL, '
        'embedding_model text NOT NULL, '
        'preprocess_id text NOT NULL, '
        'kind text NOT NULL, '
        'fitted_on text NOT NULL, '
        'body jsonb NOT NULL, '
        'dev_metrics jsonb NOT NULL, '
        'created_at timestamp with time zone DEFAULT now() NOT NULL, '
        'created_by text NOT NULL, '
        "CONSTRAINT ck_cluster_calibrations_kind CHECK (kind = 'assign_bands'), "
        "CONSTRAINT ck_cluster_calibrations_level CHECK (level IN ('class', 'identity', 'scene')), "
        "CONSTRAINT ck_cluster_calibrations_target CHECK (target IN ('item', 'region_box', 'face', 'image')), "
        'CONSTRAINT pk_cluster_calibrations PRIMARY KEY (id), '
        'CONSTRAINT fk_cluster_calibrations_project_id_projects FOREIGN KEY (project_id) '
        'REFERENCES projects(id) ON DELETE CASCADE)'
    ),
    'CREATE INDEX IF NOT EXISTS ix_cluster_calibrations_project_id ON cluster_calibrations (project_id)',
    *_protected('cluster_calibrations'),
    (
        'CREATE TRIGGER cluster_calibrations_immutable BEFORE DELETE OR UPDATE ON cluster_calibrations '
        'FOR EACH ROW EXECUTE FUNCTION cluster_calibrations_immutable()'
    ),
)

RESTORE_BACKEND_VALIDATIONS: Final[tuple[str, ...]] = (
    (
        'CREATE TABLE IF NOT EXISTS cluster_backend_validations ('
        'id uuid DEFAULT uuidv7() NOT NULL, '
        'method text NOT NULL, '
        'backend_versions jsonb NOT NULL, '
        'embedding_field text NOT NULL, '
        'dataset_pin text NOT NULL, '
        'ari_vs_cpu real NOT NULL, '
        'purity_delta real NOT NULL, '
        'graph_recall real, '
        'passed boolean NOT NULL, '
        'validated_at timestamp with time zone DEFAULT now() NOT NULL, '
        'validated_by text NOT NULL, '
        'CONSTRAINT pk_cluster_backend_validations PRIMARY KEY (id))'
    ),
)
"""Deployment data: no project column, no row-level security (revision 0002)."""

RESTORE_EVALUATIONS: Final[tuple[str, ...]] = (
    (
        'CREATE TABLE IF NOT EXISTS embedding_evaluation_runs ('
        'id uuid DEFAULT uuidv7() NOT NULL, '
        'project_id uuid NOT NULL, '
        'job_id uuid, '
        'baseline_space_id uuid NOT NULL, '
        'candidate_space_id uuid NOT NULL, '
        'protocol text NOT NULL, '
        'sample_spec jsonb NOT NULL, '
        'metrics jsonb NOT NULL, '
        'verdict text NOT NULL, '
        'created_at timestamp with time zone DEFAULT now() NOT NULL, '
        'created_by text NOT NULL, '
        'CONSTRAINT ck_embedding_evaluation_runs_distinct_spaces CHECK (baseline_space_id <> candidate_space_id), '
        'CONSTRAINT ck_embedding_evaluation_runs_protocol '
        "CHECK (protocol IN ('label_consistency_v1', 'query_set_v1')), "
        'CONSTRAINT ck_embedding_evaluation_runs_verdict '
        "CHECK (verdict IN ('better', 'tie', 'worse', 'inconclusive')), "
        'CONSTRAINT pk_embedding_evaluation_runs PRIMARY KEY (id), '
        'CONSTRAINT fk_embedding_evaluation_runs_baseline_space FOREIGN KEY (baseline_space_id) '
        'REFERENCES embedding_spaces(id) ON DELETE CASCADE, '
        'CONSTRAINT fk_embedding_evaluation_runs_candidate_space FOREIGN KEY (candidate_space_id) '
        'REFERENCES embedding_spaces(id) ON DELETE CASCADE, '
        'CONSTRAINT fk_embedding_evaluation_runs_job_id_jobs FOREIGN KEY (job_id) '
        'REFERENCES jobs(id) ON DELETE SET NULL, '
        'CONSTRAINT fk_embedding_evaluation_runs_project_id_projects FOREIGN KEY (project_id) '
        'REFERENCES projects(id) ON DELETE CASCADE)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_embedding_evaluation_runs_baseline_space_id '
        'ON embedding_evaluation_runs (baseline_space_id)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_embedding_evaluation_runs_candidate_space_id '
        'ON embedding_evaluation_runs (candidate_space_id)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_embedding_evaluation_runs_job_id ON embedding_evaluation_runs (job_id) '
        'WHERE job_id IS NOT NULL'
    ),
    'CREATE INDEX IF NOT EXISTS ix_embedding_evaluation_runs_project_id ON embedding_evaluation_runs (project_id)',
    *_protected('embedding_evaluation_runs'),
)

RESTORE_COLUMN_RULES: Final[tuple[str, ...]] = (
    (
        'ALTER TABLE cluster_partitions ADD CONSTRAINT fk_cluster_partitions_calibration_id_cluster_calibrations '
        'FOREIGN KEY (calibration_id) REFERENCES cluster_calibrations(id)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_cluster_partitions_calibration_id ON cluster_partitions (calibration_id) '
        'WHERE calibration_id IS NOT NULL'
    ),
    (
        'ALTER TABLE cluster_memberships ALTER COLUMN state DROP DEFAULT, '
        'ADD CONSTRAINT ck_cluster_memberships_state '
        "CHECK (state IN ('assigned', 'review', 'unassigned')), "
        'ADD CONSTRAINT ck_cluster_memberships_unassigned_iff_no_cluster '
        "CHECK ((state = 'unassigned') = (cluster_uid IS NULL))"
    ),
    (
        'ALTER TABLE cluster_identities '
        'ADD CONSTRAINT ck_cluster_identities_anchored_pair CHECK ((anchored_at IS NULL) = (anchored_by IS NULL)), '
        "ADD CONSTRAINT ck_cluster_identities_name_source CHECK (name_source IN ('human', 'import', 'vlm')), "
        'ADD CONSTRAINT fk_cluster_identities_promoted_class FOREIGN KEY (project_id, promoted_class_id) '
        'REFERENCES project_classes(project_id, class_id)'
    ),
    (
        'ALTER TABLE assist_loop_runs '
        'ADD CONSTRAINT ck_assist_loop_runs_preset_pair CHECK ((preset_config_id IS NULL) = (preset_revision IS NULL)), '
        'ADD CONSTRAINT fk_assist_loop_runs_preset FOREIGN KEY (preset_config_id, preset_revision) '
        'REFERENCES config_revisions(config_id, revision)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_assist_loop_runs_preset_config_id ON assist_loop_runs (preset_config_id) '
        'WHERE preset_config_id IS NOT NULL'
    ),
    # set after the add, so the rows written before the downgrade keep NULL (no person is known for them)
    (
        'ALTER TABLE config_activation_events ALTER COLUMN by_user_key SET DEFAULT op_scope_user(), '
        'ADD CONSTRAINT fk_config_activation_events_by_user_key_users FOREIGN KEY (by_user_key) '
        'REFERENCES users(user_key)'
    ),
)
