"""The objects of revision 0112_class_former_names (``docs/design/class_rename_resolution_plan.md``), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_migration_0112_class_former_names_offline.py`` compares the revision and the model with these sets;
``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons of the migrated
database (pending the wave run).
"""

from __future__ import annotations


TABLES = {'project_class_former_names'}
UNPROTECTED: set[str] = set()

COLUMNS = {
    'project_class_former_names': (
        'project_id', 'class_id', 'name_key', 'name', 'source', 'renamed_at', 'rebuilt_at',
    ),
}  # fmt: skip

# the primary key leads with (project_id, class_id), the columns of both foreign keys
PARTIAL_INDEXES = {'ix_project_class_former_names_to_rebuild'}
PLAIN_INDEXES: set[str] = set()
POLICIES = {('project_class_former_names', 'p_project_class_former_names_project')}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null, a no action
FOREIGN_KEYS = {
    ('project_class_former_names', 'project_id', 'projects', 'c'),
    ('project_class_former_names', 'project_id', 'project_classes', 'a'),
}

NAMED_CHECKS = {
    'ck_project_class_former_names_name_key',
    'ck_project_class_former_names_name',
    'ck_project_class_former_names_source',
}

NEW_SETTING_KEY = 'class_rename_repair'
