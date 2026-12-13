"""The tables of revision 0031: health findings, queue controls, statistics, imports, automation, the tree, points.

Every table has ``project_id`` and the row-level-security policy of ``schema_0010`` except ``queue_controls``
(deployment-wide, in the pattern of ``gpu_devices``) and ``geo_points`` (shared reference data, in the pattern of
``geo_places``). A table is listed after the tables it references. Closed lists are read from the model
constants, except the queue names, which are frozen here: a queue added later widens the check in its own
revision.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq
from src.db.migrations.schema_0031.values import HEALTH_KINDS, IMPORT_SUBJECT_KINDS


QUEUE_NAMES_0031 = (
    'jobs', 'interactive', 'periodic', 'arbiter', 'open_vocab', 'autolabel', 'assist_loop',
    'gpu_train', 'gpu_export', 'gpu_eval', 'cluster', 'library', 'media_remux', 'media_transcode',
    'media_render',
)  # fmt: skip
"""``TaskQueues.ALL`` as 0031 saw it; a queue added later widens the check in its own revision."""

IMPORT_SOURCE_KINDS_0031 = ('takeout', 'immich')
"""``IMPORT_SOURCE_KINDS`` as 0031 saw it; a source added later widens the check in its own revision."""

_PHOTO = 'bigint NOT NULL -> photos(photo_key) CASCADE'

LIBRARY_HEALTH_FINDINGS = Table(
    'library_health_findings',
    (
        f'finding_key bigint {IDENTITY}',
        PROJECT,
        'job_id uuid NULL -> jobs(id) SET NULL',
        'kind text NOT NULL',
        'photo_key bigint NULL -> photos(photo_key) CASCADE',
        'path text NULL',
        "detail jsonb NOT NULL DEFAULT '{}'",
        'found_at timestamptz NOT NULL DEFAULT now()',
        'dismissed_at timestamptz NULL',
        'resolved_at timestamptz NULL',
    ),
    (pk('finding_key'), ck('kind', closed_set('kind', HEALTH_KINDS))),
)

QUEUE_CONTROLS = Table(
    'queue_controls',
    ('queue text NOT NULL', 'paused_at timestamptz NULL', 'paused_by text NULL'),
    (pk('queue'), ck('queue', closed_set('queue', QUEUE_NAMES_0031))),
)

LIBRARY_STATISTICS = Table(
    'library_statistics',
    (
        'project_id uuid NOT NULL -> projects(id) CASCADE',
        'computed_at timestamptz NOT NULL DEFAULT now()',
        'body jsonb NOT NULL',
    ),
    (pk('project_id'),),
)

LIBRARY_IMPORT_ITEMS = Table(
    'library_import_items',
    (
        'project_id uuid NOT NULL -> projects(id) CASCADE',
        'source_kind text NOT NULL',
        'subject_kind text NOT NULL',
        'source_ref text NOT NULL',
        'photo_key bigint NULL -> photos(photo_key) CASCADE',
        'entity_key bigint NULL -> entities(entity_key) CASCADE',
        'fields jsonb NOT NULL',
        'op_id uuid NULL',
        'job_id uuid NULL',
        'imported_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('project_id', 'source_kind', 'subject_kind', 'source_ref'),
        ck('source_kind', closed_set('source_kind', IMPORT_SOURCE_KINDS_0031)),
        ck('subject_kind', closed_set('subject_kind', IMPORT_SUBJECT_KINDS)),
        ck('one_subject', '(photo_key IS NULL) <> (entity_key IS NULL)'),
    ),
)

AUTOMATION_RUNS = Table(
    'automation_runs',
    (
        PROJECT,
        'rule_id uuid NOT NULL -> config_documents(id) CASCADE',
        'action_id text NOT NULL',
        'action text NOT NULL',
        f'photo_key {_PHOTO}',
        'op_id uuid NOT NULL',
        'ran_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('rule_id', 'action_id', 'photo_key'),),
)

AUTOMATION_CURSORS = Table(
    'automation_cursors',
    (
        'rule_id uuid NOT NULL -> config_documents(id) CASCADE',
        PROJECT,
        'rule_revision integer NOT NULL',
        "after_xid xid8 NOT NULL DEFAULT '0'",
        'after_key bigint NOT NULL DEFAULT 0',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('rule_id'),),
)

STORAGE_TREE_LINKS = Table(
    'storage_tree_links',
    (
        f'photo_key {_PHOTO}',
        PROJECT,
        'link_path text NOT NULL',
        'template_rev integer NOT NULL',
        'written_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('photo_key'), uq('uq_storage_tree_links_link_path', 'project_id', 'link_path')),
)

GEO_POINTS = Table(
    'geo_points',
    (
        'point_id bigint NOT NULL',
        'gers_id uuid NOT NULL',
        'name text NOT NULL',
        'kind text NOT NULL',
        'lat double precision NOT NULL',
        'lon double precision NOT NULL',
        'dataset_version text NOT NULL',
    ),
    (pk('point_id'), uq('uq_geo_points_gers_id', 'gers_id')),
)

TABLES: tuple[Table, ...] = (
    LIBRARY_HEALTH_FINDINGS,
    QUEUE_CONTROLS,
    LIBRARY_STATISTICS,
    LIBRARY_IMPORT_ITEMS,
    AUTOMATION_RUNS,
    AUTOMATION_CURSORS,
    STORAGE_TREE_LINKS,
    GEO_POINTS,
)
