"""Config writes keep the person as an integer key: the author columns beside the plain label.

Revision ID: 0066_config_person_keys
Revises: 0065_near_folds_key_probe

A config revision, an activation, an activation event and the project settings stored who made them in a string
(``system`` for every writer). The string stays as the plain label of the writer (``system``, ``user`` or a named
script); the person is a key, the way ``config_documents.updated_by_user_key`` already is (revision 0036):

* ``config_revisions.created_by_user_key``, ``config_activations.activated_by_user_key``,
  ``config_activation_events.by_user_key`` and ``project_settings.updated_by_user_key``: ``bigint NULL`` with a
  foreign key to ``users(user_key)``, defaulting to ``op_scope_user()`` (NULL under the system actor).
* ``project_settings`` gets the trigger ``op_updated_by`` of 0036 (it stamps ``updated_by_user_key`` on every
  UPDATE), so no other mechanism is added; an activation's update names its key in the statement.

The statements are idempotent (``IF NOT EXISTS`` / ``IF EXISTS`` before each add), as 0061 and 0064 are: the
installed-database catch-up (``tests/db/test_installed_catchup.py``) replays every revision after the install's
version over a database that may already hold what the revision adds.

The foreign keys keep the default ``NO ACTION`` delete rule, as 0036 declares ``config_documents.updated_by_user_key``:
a person is never deleted (``users_never_deleted``; ``accounts/deletion.py`` makes the row a tombstone), so the key
stays valid and the read path still shows the plain label of someone who left.

``ADD COLUMN ... DEFAULT op_scope_user()`` has a STABLE default, evaluated once and stored in the catalogue, so no
table is rewritten; rows written before this revision keep a NULL person (history is not re-attributed).

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``ADD CONSTRAINT``, notes on defaults,
https://www.postgresql.org/docs/18/sql-altertable.html), CREATE TRIGGER
(https://www.postgresql.org/docs/18/sql-createtrigger.html).
"""

from __future__ import annotations

from typing import Final

from alembic import op


revision = '0066_config_person_keys'
down_revision = '0065_near_folds_key_probe'
branch_labels = None
depends_on = None

COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ('config_revisions', 'created_by_user_key'),
    ('config_activations', 'activated_by_user_key'),
    ('config_activation_events', 'by_user_key'),
    ('project_settings', 'updated_by_user_key'),
)
STAMPED: Final = 'project_settings'


def upgrade() -> None:
    for table, column in COLUMNS:
        op.execute(
            f'ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} bigint NULL DEFAULT op_scope_user()'
        )
        op.execute(f'ALTER TABLE {table} DROP CONSTRAINT IF EXISTS fk_{table}_{column}_users')
        op.execute(
            f'ALTER TABLE {table} ADD CONSTRAINT fk_{table}_{column}_users '
            f'FOREIGN KEY ({column}) REFERENCES users(user_key)'
        )
    op.execute(f'DROP TRIGGER IF EXISTS {STAMPED}_updated_by ON {STAMPED}')
    op.execute(
        f'CREATE TRIGGER {STAMPED}_updated_by BEFORE UPDATE ON {STAMPED} '
        'FOR EACH ROW EXECUTE FUNCTION op_updated_by()'
    )


def downgrade() -> None:
    op.execute(f'DROP TRIGGER {STAMPED}_updated_by ON {STAMPED}')
    for table, column in COLUMNS:
        op.execute(f'ALTER TABLE {table} DROP COLUMN {column}')
