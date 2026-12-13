"""The objects of revision 0083_phone_pass_progress (lane v8-e2e-backend), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_migration_0083_phone_pass_offline.py`` compares the revision and the model with these facts;
``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons.
"""

from __future__ import annotations


# appended to phone_devices after 0039's columns
ADDED_COLUMNS = {
    'phone_devices': ('in_flight', 'pass_total', 'pass_state', 'pass_started_at'),
}
NAMED_CHECKS = {'ck_phone_devices_pass_state', 'ck_phone_devices_pass_counts'}
