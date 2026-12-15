"""Revision 0098_drop_unused_schema, written out by hand from plan 24 card Q6: what it drops.

The whole-schema tests take these out of the sets earlier revisions planned; the offline revision test compares them
with the rendered statements and the models.
"""

from __future__ import annotations


DROPPED_TABLES = {'upgrade_runs'}

DROPPED_COLUMNS = {
    'model_engines': (
        'engine_sha256',
        'cuda_graphs',
        'parity_ref',
        'parity_report_key',
        'engine_storage_key',
        'build_job_id',
    ),
    'gpu_devices': ('cuda_index',),
    'cluster_partitions': ('peak_vram_mb',),
    'near_dup_runs': ('summaries_named_at',),
    'claims': ('subject_key_hint',),
}

# taken with their table or column
DROPPED_INDEXES = {'uq_upgrade_step_done', 'ix_model_engines_build_job_id'}
DROPPED_FOREIGN_KEYS = {('model_engines', 'build_job_id', 'jobs', 'n')}
DROPPED_FOREIGN_KEY_INDEXES = {('model_engines', 'build_job_id', True)}
