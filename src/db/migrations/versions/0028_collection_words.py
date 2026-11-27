"""A ``SECURITY DEFINER`` key reader for the word index of the collections.

Revision ID: 0028_collection_words
Revises: 0027_memory_event_key

The collections found by typed words (statement N1, ``ix_entity_state_words``) test ``@@``, which is not
leakproof, so under the row policy the application role walked every collection of the project. The
function, why it is a definer function and how it keeps the project isolation:
``src/db/migrations/schema_0028/collection_words.py``. The function text is this revision's own; a later
change is a new revision.

Nothing is rebuilt: the index stays as it is, only who reads it changes. The grant to the application role
is ``roles.apply_grants``'s (every function of schema ``public``), which ``db-migrate`` runs after the
upgrade.

Official documentation read: PostgreSQL 18 "Row Security Policies"
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), CREATE FUNCTION (``LEAKPROOF``,
``SECURITY DEFINER``, "Writing SECURITY DEFINER Functions Safely";
https://www.postgresql.org/docs/18/sql-createfunction.html), PL/pgSQL ``RETURN QUERY``
(https://www.postgresql.org/docs/18/plpgsql-control-structures.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0028 import collection_words


revision = '0028_collection_words'
down_revision = '0027_memory_event_key'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(collection_words.CREATE_STATEMENT)
    op.execute(collection_words.REVOKE_STATEMENT)


def downgrade() -> None:
    op.execute(collection_words.DROP_STATEMENT)
