"""The objects of revision 0102_photo_machine_captions (plan 23, card F18a), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_migration_0102_machine_captions_offline.py`` compares the revision and the model with these sets;
``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons of the migrated
database (pending the wave run).
"""

from __future__ import annotations


TABLES = {'photo_machine_captions'}
UNPROTECTED: set[str] = set()

COLUMNS = {
    'photo_machine_captions': ('project_id', 'photo_key', 'text', 'model_label', 'made_at'),
}

# the primary key leads with the project, so the project's foreign key needs no index of its own; the photo's cascade does
PARTIAL_INDEXES: set[str] = set()
PLAIN_INDEXES = {'ix_photo_machine_captions_photo_key'}
POLICIES = {('photo_machine_captions', 'p_photo_machine_captions_project')}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null, a no action
FOREIGN_KEYS = {
    ('photo_machine_captions', 'photo_key', 'photos', 'c'),
    ('photo_machine_captions', 'project_id', 'projects', 'c'),
}

NAMED_CHECKS = {'ck_photo_machine_captions_text', 'ck_photo_machine_captions_model_label'}

TEXT_MAX = 500
LABEL_MAX = 200
