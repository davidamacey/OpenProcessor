"""The objects of revision 0085_culling_faces_and_focus (plan 17, card CQ1), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_migration_0085_culling_offline.py`` compares the revision and the models with these sets;
``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons of the migrated
database (pending the wave run).
"""

from __future__ import annotations


TABLES = {'photo_face_traits', 'photo_focus_grids'}
UNPROTECTED: set[str] = set()

COLUMNS = {
    'photo_face_traits': (
        'photo_key', 'project_id', 'analyser_id', 'judged_faces', 'closed_faces', 'smiling_faces',
        'updated_at',
    ),
    'photo_focus_grids': ('photo_key', 'project_id', 'analyser_id', 'cols', 'rows', 'grid'),
}  # fmt: skip

# ``faces.eyes_open`` goes; the two scores are appended after the table's last column
DROPPED_COLUMNS = {'faces': ('eyes_open',)}
ADDED_COLUMNS = {'faces': ('eyes_closed', 'smile')}

PARTIAL_INDEXES = {
    'ix_photo_face_traits_closed',
    'ix_photo_face_traits_open',
    'ix_photo_face_traits_smiling',
}
PLAIN_INDEXES = {'ix_photo_face_traits_project_id', 'ix_photo_focus_grids_project_id'}
POLICIES = {
    ('photo_face_traits', 'p_photo_face_traits_project'),
    ('photo_focus_grids', 'p_photo_focus_grids_project'),
}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null, a no action
FOREIGN_KEYS = {
    (table, column, referenced, action)
    for table in sorted(TABLES)
    for column, referenced, action in (
        ('photo_key', 'photos', 'c'),
        ('project_id', 'projects', 'c'),
        ('analyser_id', 'analysers', 'a'),
    )
}

NAMED_CHECKS = {
    'ck_faces_eyes_closed',
    'ck_faces_smile',
    'ck_photo_face_traits_judged',
    'ck_photo_face_traits_closed',
    'ck_photo_face_traits_smiling',
    'ck_photo_focus_grids_size',
    'ck_photo_focus_grids_grid',
}

NEW_ANALYSER_KINDS = ('face_expressions', 'focus_grid')
NEW_STACK_REASON = 'raw_pair'
STACK_REASONS = ('near_copy', 'edited_copy', 'raw_pair')
