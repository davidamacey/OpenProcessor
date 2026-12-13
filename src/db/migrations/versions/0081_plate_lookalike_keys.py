"""The look-alike search key of a plate: ``txt.lookalike_key``, its index on ``box_state`` and the refreshed text copies.

Revision ID: 0081_plate_lookalike_keys
Revises: 0080_video_track_vectors

Plan 15 card PV0 (``docs/design/v080_rust/15_plates_vehicles_privacy_plan.md`` section 4.6). The owner's rule: look-alike
characters (O, Q, D and 0; I and 1; Z and 2; S and 5; G and 6; B and 8) improve a search, and two different real plates
stay two entries. So no stored fold changes. ``txt.lookalike_key(text)`` is the SQL twin of
``src.domain.region_text.lookalike_key`` (``translate`` over the same eight letters); ``ix_box_state_text_key`` indexes it
over the stored fold of every plate box, built without blocking writes; and the text-search copy ``txt.item_box_text``
holds keys from now on (``folds`` and ``del_keys``), refreshed here in chunks of a transaction each. The downgrade
rebuilds the copies from ``box_state.text_fold``, which this revision never changes, so it is exact.

The migration role is granted ``EXECUTE`` on the function and on ``txt.deletion_keys``: the generated columns of the next
revision and the expression index call them with that role's rights. The function is not ``LEAKPROOF`` (only a
superuser may set it), so a query that compares it under the application role's row-level security filters the project's
plate rows instead of using the index as a condition; the plan test says which queries rely on the index.

Official documentation read: PostgreSQL 18 string functions, ``translate``
(https://www.postgresql.org/docs/18/functions-string.html), indexes on expressions
(https://www.postgresql.org/docs/18/indexes-expressional.html), CREATE INDEX, "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html), CREATE FUNCTION (``IMMUTABLE``, ``STRICT``, ``LEAKPROOF``,
the SQL-standard body; https://www.postgresql.org/docs/18/sql-createfunction.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), PL/pgSQL transaction management (``COMMIT`` in a ``DO`` block;
https://www.postgresql.org/docs/18/plpgsql-transactions.html); Alembic "Working with Branches"
(https://alembic.sqlalchemy.org/en/latest/branches.html: a revision names its one parent in ``down_revision``, so two
revisions with the same parent are two heads).
"""

from __future__ import annotations

from src.db.migrations.schema_0081 import apply


revision = '0081_plate_lookalike_keys'
down_revision = '0080_video_track_vectors'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
