"""The person's interface preferences: one JSON object on the person's own row.

Revision ID: 0052_ui_preferences
Revises: 0051_knowledge_graph

Lane c-thumbsize. A person's tile size for each family of grids and which sidebar groups they folded must follow
them to every device, and nothing per person held it: ``project_settings`` is per project and a browser's own
storage is per device. ``users.ui_preferences`` is one ``jsonb`` object, nested by area
(``src/domain/ui_preferences.py`` names the keys and the shape of each value; the wire models of
``src/schemas/curation/accounts.py`` refuse any other). It is read and written by the person's own row under the
policy ``p_users_user`` of revision 0036, so no policy, grant or index is added: both statements are by the primary
key.

The column is ``NOT NULL`` with a constant default, which PostgreSQL 18 adds without rewriting the table; the check
keeps it an object of at most 4 kB, so a client cannot grow a person's row. The downgrade drops the check and the
column and the preferences with them.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN`` with a constant default is a catalogue
change, ``ADD CONSTRAINT``, https://www.postgresql.org/docs/18/sql-altertable.html), JSON types and
``jsonb_typeof`` (https://www.postgresql.org/docs/18/datatype-json.html,
https://www.postgresql.org/docs/18/functions-json.html), ``pg_column_size``
(https://www.postgresql.org/docs/18/functions-admin.html).
"""

from __future__ import annotations

from alembic import op


revision = '0052_ui_preferences'
down_revision = '0051_knowledge_graph'
branch_labels = None
depends_on = None

_CHECK = 'ck_users_ui_preferences'


def upgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN ui_preferences jsonb NOT NULL DEFAULT '{}'::jsonb")
    op.execute(
        f'ALTER TABLE users ADD CONSTRAINT {_CHECK} CHECK '
        "(jsonb_typeof(ui_preferences) = 'object' AND pg_column_size(ui_preferences) <= 4096)"
    )


def downgrade() -> None:
    op.execute(f'ALTER TABLE users DROP CONSTRAINT {_CHECK}')
    op.execute('ALTER TABLE users DROP COLUMN ui_preferences')
