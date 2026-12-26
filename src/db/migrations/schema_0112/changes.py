"""The frozen literals of revision 0112 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What is added (``docs/design/class_rename_resolution_plan.md``):

* ``project_class_former_names``: one row per name a rename took from a class, ``(project_id, class_id, name_key)`` its
  key. A label refers to its class by name, so these rows let the old name still mean the class. ``rebuilt_at`` is set
  on a name the upgrade's repair recorded once a rebuild of the project has read it.
* ``deployment_settings`` accepts ``class_rename_repair``, where the upgrade keeps how far its repair of earlier
  renames has read.

The primary key leads with ``(project_id, class_id)``, the columns of both foreign keys, so neither needs an index of
its own. An empty table and its index are built with ``CREATE TABLE`` and ``CREATE INDEX`` (nothing to lock).
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, closed_set, fk, pk


LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""

SOURCES: Final = ('rename', 'repair')

PROJECT_CLASS_FORMER_NAMES: Final = Table(
    'project_class_former_names',
    (
        PROJECT,
        'class_id integer NOT NULL',
        'name_key text NOT NULL',
        'name text NOT NULL',
        'source text NOT NULL',
        'renamed_at timestamptz NOT NULL DEFAULT now()',
        'rebuilt_at timestamptz',
    ),
    (
        pk('project_id', 'class_id', 'name_key'),
        fk(('project_id', 'class_id'), 'project_classes', ('project_id', 'class_id')),
        ck('name_key', "name_key ~ '^[a-z0-9_]+$'"),
        ck('name', 'length(name) BETWEEN 1 AND 200 AND name = btrim(name)'),
        ck('source', closed_set('source', SOURCES)),
    ),
)
TABLES: Final = (PROJECT_CLASS_FORMER_NAMES,)
# the repaired names no rebuild has read: the beat asks every minute which projects have one
TO_REBUILD_INDEX_SQL: Final = (
    'CREATE INDEX IF NOT EXISTS ix_project_class_former_names_to_rebuild '
    'ON project_class_former_names (project_id) '
    "WHERE source = 'repair' AND rebuilt_at IS NULL"
)

KEYS_0111: Final = (
    'local_vlm_desired',
    'vlm_paused_for_training',
    'active_serving_profile',
    'upgrade_state',
    'model_residency',
    'opentranscribe_link',
    'server_settings',
)
KEYS_0112: Final = (*KEYS_0111, 'class_rename_repair')
DELETE_ROW_SQL: Final = "DELETE FROM deployment_settings WHERE key = 'class_rename_repair'"
