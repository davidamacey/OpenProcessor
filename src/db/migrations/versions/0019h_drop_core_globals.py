"""The core global index leaves the database: its rows, ``image_contents`` and the NULL project.

Revision ID: 0019h_drop_core_globals
Revises: 0019g_project_data_sizes

Chapter 4 stage 3, lane K3a (ruling M10). The core API is the built-in ``core`` library since lanes K1
and K2: it writes ``photos``, ``faces`` and the library's own near-duplicate and grouping runs, so no
code writes a row that belongs to no project and nothing reads ``image_contents`` (the exact-content
rows of the old global index). This revision removes what is left:

* the project-less rows of the clustering and near-duplicate tables are deleted (the wipe accepted on
  14 November: the global index is re-ingested into the ``core`` library, there is no data migration).
  The immutability triggers of a ready partition and of a calibration refuse a delete of a row with no
  project, so they are off for these statements only (``ALTER TABLE ... DISABLE TRIGGER USER`` needs
  table ownership; the migration role owns the tables and has ``BYPASSRLS``, ``src/db/roles.py``);
* ``image_contents`` is dropped, with its policy, indexes and checks;
* ``project_id`` is NOT NULL on the seven clustering tables and the five near-duplicate tables that
  allowed NULL for the global index, and the ``core`` level goes from the near-duplicate level checks
  (its two ``core_has_no_*`` checks become ``has_profile``);
* the ``core`` row-level-security scope leaves with the rows it read (ruling M20): nothing sets it since
  ``core_tx`` is gone, so ``OR (project_id IS NULL AND op_scope_is_core())`` is dropped from the
  policy of every table that carried it (``ALTER POLICY``), the NULL branch from ``op_scope_allows``,
  the ``core`` case from ``op_scope_project`` (a stray ``op.scope = 'core'`` now fails closed like any
  unknown scope), the dead default-calibration read policy, and the function ``op_scope_is_core``;
* ``class_registries.migrated_from`` loses the value ``opensearch_registry_doc`` (no code writes it; a row that
  held it is set to NULL, the check keeps ``class_registry_file``);
* the erasure subjects ``faces_all`` and ``text_all`` (ruling M9: the CLI purges of all faces and all
  text run on the erasure runner) join the closed list of ``erasure_jobs.subject_kind``.

Official documentation read: PostgreSQL 18 ALTER POLICY
https://www.postgresql.org/docs/18/sql-alterpolicy.html, DROP FUNCTION
https://www.postgresql.org/docs/18/sql-dropfunction.html (refuses while a policy depends on the function),
ALTER TABLE (``DISABLE TRIGGER USER`` leaves the triggers
that implement foreign keys on, ``SET NOT NULL`` scans the table once, ``DROP CONSTRAINT``)
https://www.postgresql.org/docs/18/sql-altertable.html and CREATE POLICY
https://www.postgresql.org/docs/18/sql-createpolicy.html.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0003 import tables as near_dup_tables
from src.db.migrations.schema_0010.ddl import closed_set


# the list v0.7.0 shipped, frozen here: a released revision never reads a list later code widens
ERASURE_SUBJECT_KINDS_0019H = (
    'photo',
    'person',
    'project',
    'identity_text',
    'faces_all',
    'text_all',
)

revision = '0019h_drop_core_globals'
down_revision = '0019g_project_data_sizes'
branch_labels = None
depends_on = None

# Parents before children; a cascade removes a partition's clusters and memberships with it.
_WIPE = (
    'cluster_activation_events',
    'cluster_activations',
    'cluster_partitions',
    'cluster_identities',
    'cluster_calibrations',
    'near_dup_runs',
    'near_dup_edges',
    'near_dup_pending',
)
# Tables whose user triggers refuse the delete of a row with no project (and the children the cascade reaches).
_TRIGGERED = (
    'cluster_calibrations',
    'cluster_partitions',
    'partition_clusters',
    'cluster_memberships',
)
_NOT_NULL = (
    'cluster_calibrations',
    'cluster_partitions',
    'cluster_identities',
    'partition_clusters',
    'cluster_memberships',
    'cluster_activations',
    'cluster_activation_events',
    'near_dup_runs',
    'near_dup_groups',
    'near_dup_members',
    'near_dup_edges',
    'near_dup_pending',
)
_LEVEL_CHECKED = ('near_dup_runs', 'near_dup_edges', 'near_dup_pending')
_SUBJECTS_BEFORE = ('photo', 'person', 'project', 'identity_text')
_DIRECT = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'
_WITH_CORE = f'{_DIRECT} OR (project_id IS NULL AND (SELECT op_scope_is_core()))'
# Every table whose ``p_<table>_project`` policy carried the core branch (``image_contents`` is dropped above).
_CORE_POLICY_TABLES = (
    'jobs',
    'events',
    'config_documents',
    'models',
    *_NOT_NULL,
)
_DEFAULT_READ = 'project_id IS NULL OR op_scope_allows(project_id)'
_IS_CORE_SQL = """
CREATE FUNCTION op_scope_is_core() RETURNS boolean
  LANGUAGE sql STABLE AS $$
  SELECT coalesce(current_setting('op.scope', true) = 'core', false) $$
"""
_ALLOWS_SQL = """
CREATE OR REPLACE FUNCTION op_scope_allows(pid uuid) RETURNS boolean
  LANGUAGE sql STABLE AS $$
  SELECT op_scope_is_deployment() OR pid = op_scope_project()@CORE@ $$
"""
_SCOPE_PROJECT_SQL = """
CREATE OR REPLACE FUNCTION op_scope_project() RETURNS uuid
  LANGUAGE plpgsql STABLE AS $$
  BEGIN
    CASE current_setting('op.scope', true)
      WHEN 'project' THEN
        IF coalesce(current_setting('op.project_id', true), '') = '' THEN
          RAISE EXCEPTION 'project_not_bound' USING ERRCODE = 'insufficient_privilege';
        END IF;
        RETURN current_setting('op.project_id', true)::uuid;
      WHEN 'deployment' THEN RETURN NULL;@CORE@
      ELSE RAISE EXCEPTION 'scope_not_set' USING ERRCODE = 'insufficient_privilege';
    END CASE;
  END $$
"""


def _set_policies(expression: str) -> None:
    for table in _CORE_POLICY_TABLES:
        op.execute(
            f'ALTER POLICY p_{table}_project ON {table} USING ({expression}) WITH CHECK ({expression})'
        )


def _drop_core_scope() -> None:
    _set_policies(_DIRECT)
    op.execute('DROP POLICY p_cluster_calibrations_default_read ON cluster_calibrations')
    op.execute(_ALLOWS_SQL.replace('@CORE@', ''))
    op.execute(_SCOPE_PROJECT_SQL.replace('@CORE@', ''))
    op.execute('DROP FUNCTION op_scope_is_core()')


def _restore_core_scope() -> None:
    op.execute(_IS_CORE_SQL)
    op.execute(_ALLOWS_SQL.replace('@CORE@', '\n         OR (pid IS NULL AND op_scope_is_core())'))
    op.execute(_SCOPE_PROJECT_SQL.replace('@CORE@', "\n      WHEN 'core'       THEN RETURN NULL;"))
    op.execute(
        'CREATE POLICY p_cluster_calibrations_default_read ON cluster_calibrations FOR SELECT '
        f'USING ({_DEFAULT_READ})'
    )


def _set_level_check(table: str, levels: str) -> None:
    op.execute(f'ALTER TABLE {table} DROP CONSTRAINT ck_{table}_level')
    op.execute(f'ALTER TABLE {table} ADD CONSTRAINT ck_{table}_level CHECK (level IN ({levels}))')


def _set_subjects(values: tuple[str, ...]) -> None:
    op.execute('ALTER TABLE erasure_jobs DROP CONSTRAINT ck_erasure_jobs_subject_kind')
    op.execute(
        'ALTER TABLE erasure_jobs ADD CONSTRAINT ck_erasure_jobs_subject_kind '
        f'CHECK ({closed_set("subject_kind", values)})'
    )


def _set_migrated_from(values: str) -> None:
    op.execute('ALTER TABLE class_registries DROP CONSTRAINT ck_class_registries_migrated_from')
    op.execute(
        'ALTER TABLE class_registries ADD CONSTRAINT ck_class_registries_migrated_from '
        f'CHECK (migrated_from IN ({values}))'
    )


def upgrade() -> None:
    op.execute(
        "UPDATE class_registries SET migrated_from = NULL WHERE migrated_from = 'opensearch_registry_doc'"
    )
    _set_migrated_from("'class_registry_file'")
    for table in _TRIGGERED:
        op.execute(f'ALTER TABLE {table} DISABLE TRIGGER USER')
    for table in _WIPE:
        op.execute(f'DELETE FROM {table} WHERE project_id IS NULL')  # nosec B608  names from the constant above
    for table in _TRIGGERED:
        op.execute(f'ALTER TABLE {table} ENABLE TRIGGER USER')
    op.execute('DROP TABLE image_contents')
    for table in _NOT_NULL:
        op.execute(f'ALTER TABLE {table} ALTER COLUMN project_id SET NOT NULL')
    for table in _LEVEL_CHECKED:
        _set_level_check(table, "'image', 'item'")
    op.execute('ALTER TABLE near_dup_runs DROP CONSTRAINT ck_near_dup_runs_core_has_no_project')
    op.execute('ALTER TABLE near_dup_runs DROP CONSTRAINT ck_near_dup_runs_core_has_no_profile')
    op.execute(
        'ALTER TABLE near_dup_runs ADD CONSTRAINT ck_near_dup_runs_has_profile '
        'CHECK (profile_config_id IS NOT NULL)'
    )
    _drop_core_scope()
    _set_subjects(ERASURE_SUBJECT_KINDS_0019H)


def downgrade() -> None:
    _set_migrated_from("'class_registry_file', 'opensearch_registry_doc'")
    _set_subjects(_SUBJECTS_BEFORE)
    _restore_core_scope()
    _set_policies(_WITH_CORE)
    op.execute('ALTER TABLE near_dup_runs DROP CONSTRAINT ck_near_dup_runs_has_profile')
    op.execute(
        'ALTER TABLE near_dup_runs ADD CONSTRAINT ck_near_dup_runs_core_has_no_project '
        "CHECK ((level = 'core') = (project_id IS NULL))"
    )
    op.execute(
        'ALTER TABLE near_dup_runs ADD CONSTRAINT ck_near_dup_runs_core_has_no_profile '
        "CHECK ((level = 'core') = (profile_config_id IS NULL))"
    )
    for table in _LEVEL_CHECKED:
        _set_level_check(table, "'image', 'item', 'core'")
    for table in _NOT_NULL:
        op.execute(f'ALTER TABLE {table} ALTER COLUMN project_id DROP NOT NULL')
    near_dup_tables._create_contents()
    op.execute('ALTER TABLE image_contents ENABLE ROW LEVEL SECURITY')
    op.execute('ALTER TABLE image_contents FORCE ROW LEVEL SECURITY')
    op.execute(
        f'CREATE POLICY p_image_contents_project ON image_contents FOR ALL '
        f'USING ({_WITH_CORE}) WITH CHECK ({_WITH_CORE})'
    )
    op.execute(
        'ALTER TABLE image_contents ADD CONSTRAINT ck_image_contents_core_only '
        'CHECK (project_id IS NULL)'
    )
