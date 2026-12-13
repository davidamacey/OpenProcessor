"""Three ``SECURITY DEFINER`` readers for the plate searches of videos by look-alike key and the tracks of a place.

Revision ID: 0093_plate_search_reads
Revises: 0090_export_template_kind

Plan 15 card PV5 (``docs/design/v080_rust/15_plates_vehicles_privacy_plan.md`` sections 4.5 and 4.6). A search by
look-alike key reads the deletion keys, the trigram and the place of the readings and tracks of videos; none of those
quals is leakproof, so under row-level security the application role would read every plate row of the project instead
of the index (a photo's look-alike key is the stored column ``box_state.text_key``, which needs no function). The functions and why they are definer functions:
``src/db/migrations/schema_0093/definer_reads.py`` (the pattern of revision 0024). The function text is this revision's
own; a later change is a new revision. No table, column or index changes.

The plan numbers this revision after the one the coordinator may still add (0091); the coordinator renumbers it and
rewires ``down_revision`` at merge when the chain has moved.

Official documentation read: PostgreSQL 18 "Row Security Policies" (https://www.postgresql.org/docs/18/ddl-rowsecurity.html),
CREATE FUNCTION (``LEAKPROOF``, ``SECURITY DEFINER``, "Writing SECURITY DEFINER Functions Safely";
https://www.postgresql.org/docs/18/sql-createfunction.html), pg_trgm and fuzzystrmatch
(https://www.postgresql.org/docs/18/pgtrgm.html, https://www.postgresql.org/docs/18/fuzzystrmatch.html), PL/pgSQL
``RETURN QUERY`` (https://www.postgresql.org/docs/18/plpgsql-control-structures.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0093 import apply


revision = '0093_plate_search_reads'
down_revision = '0090_export_template_kind'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
