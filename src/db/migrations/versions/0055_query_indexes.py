"""The indexes the database query audit of 2026-12-05 asked for: work lists, job gauges, and every foreign key.

Revision ID: 0055_query_indexes
Revises: 0054_vchord_indexes

Lane c-dbfix-a. The audit read ``pg_stat_statements`` and the plans of a live install (92 projects, the biggest 76,000
items) and found statements that read another project's rows or a whole table for lack of an index. Each index below
names the statement it serves.

* ``ix_item_state_project_key (project_id, item_key)``: the VLM worker's next-pending read
  (``vlm_work.pending_ids``, 74 percent of all database time) is ``ORDER BY item_key LIMIT`` of one project; the
  primary key walks every project's keys and filters the rest away. Every other per-project walk of ``item_state`` in key
  order takes the same index.
* ``ix_photo_capture_project_key (project_id, photo_key)`` serves ``max(photo_key)`` of a project (``library_report``);
  it also leads with ``project_id``, so it replaces the foreign-key index ``ix_photo_capture_project_id``, which is
  dropped (an index that is a prefix of another is a second write for nothing).
* ``ix_faces_project_key (project_id, face_key)`` serves the unheld-faces count from a mark (``person_faces``).
* ``ix_geo_places_admin1 (country_code, admin1_code, geonames_id)`` serves the name of a first-level region by its code
  (``library_place_reads.admin1_names``, the region type-ahead): one probe per region, not the region's places.
* ``ix_jobs_open`` (kind, status, with ``queued_at`` carried) over the four open statuses serves the job gauges as an
  index-only scan of the few open rows instead of the table; ``ix_jobs_paused`` the sweep of a system pause;
  ``ix_jobs_finished_at`` the retention delete (the oldest finished rows) and the 24-hour failure gauge.
* One index for every foreign key that had none: deleting a job (retention, a project's delete) or a partition looked
  its referencing rows up by a scan of each referencing table (3,626 job rows deleted, 3,700 scans of ``events``,
  ``near_dup_pending``, ``ingest_source_files`` and ``label_operations`` in the audit window). A nullable column gets
  a partial index ``WHERE <column> IS NOT NULL`` (the repository's rule), a ``NOT NULL`` one a plain index; the names
  are ``ix_<table>_<column>``. Foreign keys that point at a catalogue no row of which is ever deleted (``analysers``,
  ``claim_kinds``, ``users`` -- ``users_never_deleted`` -- and ``embedding_model_versions``) are left as they are;
  ``tests/db/test_foreign_key_indexes.py`` reads the catalog and fails on any other foreign key without a leading index.

Every index is built with ``CREATE INDEX CONCURRENTLY`` (``src/db/migrations/concurrent.py``): no lock that blocks
writes, so a library keeps ingesting while the revision runs. The ``item_state`` index is the largest build (about 630,000
rows on the audited install: seconds); the others sit on tables of at most a few hundred thousand rows. A failed build
leaves an INVALID index that the next run drops first. The downgrade drops them all and restores
``ix_photo_capture_project_id``.

Official documentation read: PostgreSQL 18 CREATE INDEX (building indexes concurrently, partial indexes, ``INCLUDE``,
https://www.postgresql.org/docs/18/sql-createindex.html), partial indexes and index-only scans
(https://www.postgresql.org/docs/18/indexes-partial.html, https://www.postgresql.org/docs/18/indexes-index-only-scans.html),
foreign keys and the lookups a delete runs (https://www.postgresql.org/docs/18/ddl-constraints.html, "Foreign Keys":
"it is often a good idea to index the referencing columns too").
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0055_query_indexes'
down_revision = '0054_vchord_indexes'
branch_labels = None
depends_on = None

# (table, column, nullable): the foreign keys that had no index
FOREIGN_KEY_INDEXES: tuple[tuple[str, str, bool], ...] = (
    ('api_keys', 'project_id', True),
    ('auth_flows', 'session_key', True),
    ('cluster_activation_events', 'project_id', False),
    ('cluster_calibrations', 'project_id', False),
    ('config_documents', 'cloned_from_id', True),
    ('jobs', 'parent_job_id', True),
    ('stream_worker_claims', 'project_id', False),
    ('bakeoff_runs', 'project_id', False),
    ('combine_runs', 'target_project_id', False),
    ('dataset_exports', 'job_id', True),
    ('dataset_exports', 'project_id', False),
    ('dataset_uploads', 'extract_job_id', True),
    ('dataset_uploads', 'project_id', False),
    ('embedding_spaces', 'built_by_job_id', True),
    ('events', 'job_id', True),
    ('gpu_reservations', 'holder_job_id', False),
    ('ingest_source_files', 'job_id', True),
    ('near_dup_pending', 'claimed_by_job_id', True),
    ('projection_states', 'job_id', True),
    ('vlm_usage_hourly', 'endpoint_config_id', False),
    ('assist_loop_runs', 'preset_config_id', True),
    ('cluster_partitions', 'calibration_id', True),
    ('cluster_partitions', 'job_id', True),
    ('cluster_partitions', 'profile_config_id', True),
    ('cluster_partitions', 'parent_partition_id', True),
    ('combine_sources', 'source_project_id', True),
    ('config_activations', 'config_id', False),
    ('dataset_imports', 'undo_job_id', True),
    ('dataset_imports', 'project_id', False),
    ('dataset_imports', 'upload_id', True),
    ('embedding_evaluation_runs', 'job_id', True),
    ('embedding_evaluation_runs', 'project_id', False),
    ('embedding_evaluation_runs', 'baseline_space_id', False),
    ('embedding_evaluation_runs', 'candidate_space_id', False),
    ('embedding_reindex_runs', 'project_id', False),
    ('embedding_reindex_runs', 'space_id', False),
    ('near_dup_runs', 'profile_config_id', True),
    ('near_dup_runs', 'parent_run_id', True),
    ('near_dup_runs', 'job_id', True),
    ('region_text_runs', 'job_id', True),
    ('region_text_runs', 'profile_config_id', True),
    ('training_runs', 'project_id', False),
    ('cluster_activations', 'serving_partition_id', False),
    ('cluster_activations', 'pending_partition_id', True),
    ('cluster_identities', 'last_partition_id', True),
    ('cluster_identities', 'project_id', False),
    ('cluster_identities', 'first_partition_id', True),
    ('holdout_freezes', 'near_dup_item_run_id', True),
    ('holdout_freezes', 'project_id', False),
    ('holdout_freezes', 'near_dup_image_run_id', True),
    ('label_operations', 'job_id', True),
    ('assist_loop_nodes', 'label_op_id', True),
    ('assist_loop_reviews', 'label_op_id', True),
    ('holdout_near_dup_moves', 'freeze_id', True),
    ('holdout_near_dup_moves', 'run_id', True),
    ('model_engines', 'model_id', False),
    ('model_engines', 'build_job_id', True),
    ('model_shares', 'consumer_project_id', False),
    ('partition_clusters', 'cluster_uid', False),
    ('promotions', 'job_id', True),
    ('promotions', 'model_id', False),
    ('promotions', 'project_id', False),
)

_OPEN_STATUSES = "'queued', 'running', 'paused', 'interrupted'"

# (name, statement): the indexes that serve one statement each
_OTHER: tuple[tuple[str, str], ...] = (
    (
        'ix_item_state_project_key',
        'CREATE INDEX CONCURRENTLY ix_item_state_project_key ON item_state (project_id, item_key)',
    ),
    (
        'ix_photo_capture_project_key',
        'CREATE INDEX CONCURRENTLY ix_photo_capture_project_key ON photo_capture (project_id, photo_key)',
    ),
    (
        'ix_faces_project_key',
        'CREATE INDEX CONCURRENTLY ix_faces_project_key ON faces (project_id, face_key)',
    ),
    (
        'ix_geo_places_admin1',
        (
            'CREATE INDEX CONCURRENTLY ix_geo_places_admin1 '
            'ON geo_places (country_code, admin1_code, geonames_id)'
        ),
    ),
    (
        'ix_jobs_open',
        (
            'CREATE INDEX CONCURRENTLY ix_jobs_open ON jobs (kind, status) INCLUDE (queued_at) '
            f'WHERE status IN ({_OPEN_STATUSES})'
        ),
    ),
    (
        'ix_jobs_paused',
        "CREATE INDEX CONCURRENTLY ix_jobs_paused ON jobs (updated_at) WHERE status = 'paused'",
    ),
    (
        'ix_jobs_finished_at',
        'CREATE INDEX CONCURRENTLY ix_jobs_finished_at ON jobs (finished_at)',
    ),
)
_REPLACED = 'ix_photo_capture_project_id'


def _foreign_key_statements() -> list[tuple[str, str]]:
    out = []
    for table, column, nullable in FOREIGN_KEY_INDEXES:
        name = f'ix_{table}_{column}'
        where = f' WHERE {column} IS NOT NULL' if nullable else ''
        out.append((name, f'CREATE INDEX CONCURRENTLY {name} ON {table} ({column}){where}'))
    return out


def upgrade() -> None:
    for name, create in [*_OTHER, *_foreign_key_statements()]:
        build_index(name, create)
    drop_index(_REPLACED)


def downgrade() -> None:
    build_index(_REPLACED, f'CREATE INDEX CONCURRENTLY {_REPLACED} ON photo_capture (project_id)')
    for name, _ in reversed([*_OTHER, *_foreign_key_statements()]):
        drop_index(name)
