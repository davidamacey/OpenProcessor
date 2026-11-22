"""The name a machine gave an entity, kept on its identity row.

Revision ID: 0019a_entity_machine_name
Revises: 0019_library

Chapter 4, lane GF (fix pass, the coordinator's ruling on review item F5). The entity fold took a
machine entity's base name (a keyword read from a file, a place) from the entity's own stored
``entity_state`` row; after a person renamed it that row holds the person's name, so withdrawing the
rename kept it and a rebuild could not reproduce the row. ``entities.machine_name`` holds the name the
machine wrote, once, when it created the entity (``create_machine_entity``); the fold's base reads it.
A person's entity has none (``NULL``). The backfill copies the stored name of every machine entity:
before this revision no rename claim could exist yet (the rename routes come later in chapter 4), so
that name is the machine's.

``ADD COLUMN`` without a default changes only the catalogue; the backfill touches the machine entities
only.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``DROP COLUMN``;
https://www.postgresql.org/docs/18/sql-altertable.html) and UPDATE with ``FROM``
(https://www.postgresql.org/docs/18/sql-update.html); Alembic ``op.execute``
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from alembic import op


revision = '0019a_entity_machine_name'
down_revision = '0019_library'
branch_labels = None
depends_on = None

ADD = 'ALTER TABLE entities ADD COLUMN machine_name text'
BACKFILL = (
    'UPDATE entities e SET machine_name = s.name FROM entity_state s '
    'WHERE s.entity_key = e.entity_key AND e.analyser_id IS NOT NULL'
)
DROP = 'ALTER TABLE entities DROP COLUMN machine_name'


def upgrade() -> None:
    op.execute(ADD)
    op.execute(BACKFILL)


def downgrade() -> None:
    op.execute(DROP)
