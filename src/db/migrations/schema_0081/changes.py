"""The frozen literals and statements of revision 0081 (the revision file only calls :mod:`apply`).

The pass a phone reports while it uploads, on its ``phone_devices`` row: ``in_flight`` uploads not finished yet of
``pass_total`` the pass was asked to send, ``pass_state`` (``idle``, ``running`` or ``deferred``) and when the pass
began. The names are written out here and never imported from the live code, whose values may change again.

Each column is added with a constant default, which PostgreSQL 18 stores in the catalogue without rewriting the table
(https://www.postgresql.org/docs/18/sql-altertable.html, "Notes"): a device row keeps ``idle``, ``0``, ``0``. The two
checks are added ``NOT VALID`` and validated (every existing row holds them at once), and a re-run drops them first,
so every step may be replayed by the installed-database catch-up.
"""

from __future__ import annotations

from typing import Final


PASS_STATES: Final = ('idle', 'running', 'deferred')

ADD_COLUMNS: Final = (
    'ALTER TABLE phone_devices ADD COLUMN IF NOT EXISTS in_flight integer NOT NULL DEFAULT 0',
    'ALTER TABLE phone_devices ADD COLUMN IF NOT EXISTS pass_total integer NOT NULL DEFAULT 0',
    "ALTER TABLE phone_devices ADD COLUMN IF NOT EXISTS pass_state text NOT NULL DEFAULT 'idle'",
    'ALTER TABLE phone_devices ADD COLUMN IF NOT EXISTS pass_started_at timestamptz NULL',
)
_STATES = ', '.join(f"'{s}'" for s in PASS_STATES)
ADD_CHECKS: Final = (
    'ALTER TABLE phone_devices DROP CONSTRAINT IF EXISTS ck_phone_devices_pass_state',
    f'ALTER TABLE phone_devices ADD CONSTRAINT ck_phone_devices_pass_state CHECK (pass_state IN ({_STATES})) NOT VALID',
    'ALTER TABLE phone_devices VALIDATE CONSTRAINT ck_phone_devices_pass_state',
    'ALTER TABLE phone_devices DROP CONSTRAINT IF EXISTS ck_phone_devices_pass_counts',
    'ALTER TABLE phone_devices ADD CONSTRAINT ck_phone_devices_pass_counts CHECK (in_flight >= 0 AND in_flight <= pass_total) NOT VALID',
    'ALTER TABLE phone_devices VALIDATE CONSTRAINT ck_phone_devices_pass_counts',
)
DROP_CHECKS: Final = (
    'ALTER TABLE phone_devices DROP CONSTRAINT IF EXISTS ck_phone_devices_pass_counts',
    'ALTER TABLE phone_devices DROP CONSTRAINT IF EXISTS ck_phone_devices_pass_state',
)
DROP_COLUMNS: Final = (
    'ALTER TABLE phone_devices DROP COLUMN IF EXISTS pass_started_at',
    'ALTER TABLE phone_devices DROP COLUMN IF EXISTS pass_state',
    'ALTER TABLE phone_devices DROP COLUMN IF EXISTS pass_total',
    'ALTER TABLE phone_devices DROP COLUMN IF EXISTS in_flight',
)
LOCK_TIMEOUT: Final = '60s'
