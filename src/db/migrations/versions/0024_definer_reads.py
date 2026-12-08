"""Six ``SECURITY DEFINER`` key readers for the index conditions row-level security keeps off their index.

Revision ID: 0024_definer_reads
Revises: 0023_search_project_gin

The word search (``ix_photo_search_doc``), the photos of a map viewport or a track's box
(``ix_photo_state_location``, ``ix_photo_capture_location``), the track of a moment
(``ix_media_tracks_span``) and the live decisions of an exclusion rule (``ix_claims_exclusion_rule``)
test operators that are not leakproof, so under the policies the application role read every row of the
project. The functions, why they are definer functions and how they keep the project
isolation: ``src/db/migrations/schema_0024/definer_reads.py``. The function text is this revision's
own; a later change is a new revision.

Nothing is rebuilt: the indexes stay as they are, only who reads them changes. The grants to the
application role are ``roles.apply_grants``'s (every function of schema ``public``), which
``db-migrate`` runs after the upgrade.

Official documentation read: PostgreSQL 18 "Row Security Policies"
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), CREATE FUNCTION (``LEAKPROOF``,
``SECURITY DEFINER``, "Writing SECURITY DEFINER Functions Safely", ``SET`` of a configuration
parameter; https://www.postgresql.org/docs/18/sql-createfunction.html), PL/pgSQL ``RETURN QUERY`` and
``plpgsql.variable_conflict`` (https://www.postgresql.org/docs/18/plpgsql-control-structures.html,
https://www.postgresql.org/docs/18/plpgsql-implementation.html), ``plan_cache_mode``
(https://www.postgresql.org/docs/18/runtime-config-query.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0024 import definer_reads


revision = '0024_definer_reads'
down_revision = '0023_search_project_gin'
branch_labels = None
depends_on = None


def upgrade() -> None:
    for statement in definer_reads.CREATE_STATEMENTS:
        op.execute(statement)
    op.execute(definer_reads.REVOKE_STATEMENT)


def downgrade() -> None:
    op.execute(definer_reads.DROP_STATEMENT)
