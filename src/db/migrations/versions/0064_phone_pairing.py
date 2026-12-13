"""Connect a phone by approving it on the signed-in computer: pairing rows in ``phone_connect_codes``.

Revision ID: 0064_phone_pairing
Revises: 0063_phone_chain_floor

Lane c-pwsignin (plan ``docs/design/phone_approve_connect_plan.md``). The signed-in computer makes a one-time code
that the Phones page draws in the QR code; the phone claims it with its name and its PKCE challenge, the computer
approves the named phone, and the phone polls for its key (RFC 8628 sections 3.2, 3.5 and 5;
https://www.rfc-editor.org/rfc/rfc8628). A pairing row is a connect code (the same SHA-256 key, owner, library,
expiry, single use, prune and policy), so it lives in the same table:

* ``pairing_id`` (the public id the computer polls by, unique; ``NULL`` on a code of the browser path),
  ``claimed_at``, ``approved_at``, ``denied_at`` and ``polled_at`` (the RFC 8628 ``slow_down`` clock).
* ``device_name``, ``platform``, ``challenge`` and ``state`` become nullable: a pairing row has no device until it
  is claimed and never has the browser's ``state``. ``ck_phone_connect_codes_kind`` keeps every browser-path row as
  it was (all four set, no pairing column) and makes the three device columns of a pairing row arrive together
  with ``claimed_at``; ``ck_phone_connect_codes_verdict`` allows one verdict and only after a claim.
* ``audit_events.kind`` gains ``device_pairing_approved`` and ``device_pairing_denied`` (``access.AUDIT_KINDS``).

Adding nullable columns without defaults and dropping ``NOT NULL`` change only the catalogue; the new checks scan
the table once (it holds only codes younger than five minutes). The downgrade deletes the pairing rows (live
codes of at most five minutes) before it restores ``NOT NULL``, and restores the audit list ``NOT VALID``.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``ALTER COLUMN ... DROP NOT NULL``,
``ADD CONSTRAINT``, https://www.postgresql.org/docs/18/sql-altertable.html), Constraints (unique constraints and
nulls, https://www.postgresql.org/docs/18/ddl-constraints.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0036 import access


PAIRING_KIND_CHECK = '(pairing_id IS NULL AND device_name IS NOT NULL AND platform IS NOT NULL AND challenge IS NOT NULL AND state IS NOT NULL AND claimed_at IS NULL AND approved_at IS NULL AND denied_at IS NULL AND polled_at IS NULL) OR (pairing_id IS NOT NULL AND state IS NULL AND (claimed_at IS NULL) = (device_name IS NULL) AND (claimed_at IS NULL) = (platform IS NULL) AND (claimed_at IS NULL) = (challenge IS NULL))'
PAIRING_VERDICT_CHECK = '(approved_at IS NULL OR denied_at IS NULL) AND (claimed_at IS NOT NULL OR (approved_at IS NULL AND denied_at IS NULL))'

revision = '0064_phone_pairing'
down_revision = '0063_phone_chain_floor'
branch_labels = None
depends_on = None

_AUDIT = ('audit_events', 'kind', 'kind')

UP: tuple[str, ...] = (
    # Re-runnable over a finished revision (the migration tests set the version back and run the chain again).
    (
        'ALTER TABLE phone_connect_codes '
        'DROP CONSTRAINT IF EXISTS ck_phone_connect_codes_verdict, '
        'DROP CONSTRAINT IF EXISTS ck_phone_connect_codes_kind, '
        'DROP CONSTRAINT IF EXISTS uq_phone_connect_codes_pairing_id'
    ),
    (
        'ALTER TABLE phone_connect_codes '
        'ADD COLUMN IF NOT EXISTS pairing_id uuid NULL, '
        'ADD COLUMN IF NOT EXISTS claimed_at timestamptz NULL, '
        'ADD COLUMN IF NOT EXISTS approved_at timestamptz NULL, '
        'ADD COLUMN IF NOT EXISTS denied_at timestamptz NULL, '
        'ADD COLUMN IF NOT EXISTS polled_at timestamptz NULL, '
        'ALTER COLUMN device_name DROP NOT NULL, '
        'ALTER COLUMN platform DROP NOT NULL, '
        'ALTER COLUMN challenge DROP NOT NULL, '
        'ALTER COLUMN state DROP NOT NULL, '
        'ADD CONSTRAINT uq_phone_connect_codes_pairing_id UNIQUE (pairing_id), '
        f'ADD CONSTRAINT ck_phone_connect_codes_kind CHECK ({PAIRING_KIND_CHECK}), '
        f'ADD CONSTRAINT ck_phone_connect_codes_verdict CHECK ({PAIRING_VERDICT_CHECK})'
    ),
    *swap_check(*_AUDIT, access.AUDIT_KINDS),
)

DOWN: tuple[str, ...] = (
    *swap_check(
        *_AUDIT,
        tuple(k for k in access.AUDIT_KINDS if k not in access.PAIRING_AUDIT_KINDS),
        ' NOT VALID',
    ),
    'DELETE FROM phone_connect_codes WHERE pairing_id IS NOT NULL',
    (
        'ALTER TABLE phone_connect_codes '
        'DROP CONSTRAINT ck_phone_connect_codes_verdict, '
        'DROP CONSTRAINT ck_phone_connect_codes_kind, '
        'DROP CONSTRAINT uq_phone_connect_codes_pairing_id, '
        'ALTER COLUMN state SET NOT NULL, '
        'ALTER COLUMN challenge SET NOT NULL, '
        'ALTER COLUMN platform SET NOT NULL, '
        'ALTER COLUMN device_name SET NOT NULL, '
        'DROP COLUMN polled_at, '
        'DROP COLUMN denied_at, '
        'DROP COLUMN approved_at, '
        'DROP COLUMN claimed_at, '
        'DROP COLUMN pairing_id'
    ),
)


def upgrade() -> None:
    for statement in UP:
        op.execute(statement)


def downgrade() -> None:
    for statement in DOWN:
        op.execute(statement)
