"""The objects of revision 0063_phone_chain_floor (lane c-pruneck), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still
fail. ``tests/storage/test_phone_chain_floor_offline.py`` compares the revision with these columns;
``_storage_plan.py`` and the phone schema tests merge them into the whole-schema comparisons.
"""

from __future__ import annotations


# the floor a device's chain of acks began under, appended after 0039
ADDED_COLUMNS = {'phone_sync_checkpoints': ('chain_floor',)}
