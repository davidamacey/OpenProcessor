"""The objects of revision 0056_playable_attempts (lane c-storyboard), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still
fail. ``tests/storage/test_playable_attempts_schema_offline.py`` compares the revision with these columns;
``_storage_plan.py`` and the library schema tests merge them into the whole-schema comparisons.
"""

from __future__ import annotations


# a prepared copy counts its attempts at the same stream facts and keeps the digest of those facts;
# both are appended to the table, after 0041's photo_key
ADDED_COLUMNS = {'video_playables': ('attempts', 'facts_digest')}
