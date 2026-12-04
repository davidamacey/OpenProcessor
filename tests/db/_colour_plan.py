"""The objects of revision 0047_colour_strengths, written by hand from ``docs/design/colour_naming_v2_plan.md`` section 5.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_colour_strengths_offline.py`` compares the models and the rendered revision with these sets;
``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py`` merge them into the whole-schema
comparisons and compare the migrated database.
"""

from __future__ import annotations


TABLES = {'photo_colours'}

COLUMNS = {'photo_colours': ('project_id', 'photo_key', 'colour', 'strength')}

# a photo's colours leave the array column of ``photo_signals`` for the rows of ``photo_colours``; the flag that the
# branch counted them is the table's last column
ADDED_COLUMNS = {'photo_signals': ('colours_read',)}
DROPPED_COLUMNS = {'photo_signals': ('colours',)}

# what the move replaces, written out for the whole-schema merges to subtract: the GIN index of the array
DROPPED_PLAIN_INDEXES = {'ix_photo_signals_colours'}

# the filter and the ranked list of one colour (C1, C1b), and the project foreign key
PLAIN_INDEXES = {'ix_photo_colours_project_id', 'ix_photo_colours_strength'}

NAMED_CHECKS = {'ck_photo_colours_colour', 'ck_photo_colours_strength'}

POLICIES = {('photo_colours', 'p_photo_colours_project')}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade
FOREIGN_KEYS = {
    ('photo_colours', 'project_id', 'projects', 'c'),
    ('photo_colours', 'photo_key', 'photos', 'c'),
}

# the definer function of the dropped index
DROPPED_FUNCTIONS = {'op_photos_with_colours'}
