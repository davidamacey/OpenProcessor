"""The objects of revision 0108_erasure_redrive (an erasure that stopped can be finished), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_migration_0108_erasure_redrive_offline.py`` compares the revision and the models with these sets;
``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons of the migrated
database (pending the wave run).
"""

from __future__ import annotations


# how far the erasure reached and who it acted as, appended to ``erasure_jobs``
ADDED_COLUMNS = {'erasure_jobs': ('reach_copies', 'actor_user_key')}
# the rows with work left
PARTIAL_INDEXES = {'ix_erasure_jobs_work_left'}
# member files by their key
PLAIN_INDEXES = {'ix_photo_files_storage_key'}
# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: a no action
FOREIGN_KEYS = {('erasure_jobs', 'actor_user_key', 'users', 'a')}
