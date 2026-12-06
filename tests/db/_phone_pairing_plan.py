"""The objects of revision 0064_phone_pairing (lane c-pwsignin), written by hand from
``docs/design/phone_approve_connect_plan.md``.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_phone_pairing_offline.py`` compares the revision and the model with these facts;
``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons.
"""

from __future__ import annotations


# appended to phone_connect_codes after 0039's columns
ADDED_COLUMNS = {
    'phone_connect_codes': ('pairing_id', 'claimed_at', 'approved_at', 'denied_at', 'polled_at'),
}
# the columns that a pairing row leaves empty until it is claimed (or forever: state)
NOW_NULLABLE = {'phone_connect_codes': ('device_name', 'platform', 'challenge', 'state')}
UNIQUE_CONSTRAINTS = {'uq_phone_connect_codes_pairing_id'}
NAMED_CHECKS = {'ck_phone_connect_codes_kind', 'ck_phone_connect_codes_verdict'}
AUDIT_KINDS = ('device_pairing_approved', 'device_pairing_denied')
