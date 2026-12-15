"""Drop the research tables and columns no feature was built on.

Revision ID: 0099_drop_unbuilt_research
Revises: 0098_drop_unused_schema

Plan 24 card Q6, the decided part of its drop list: ``cluster_calibrations`` with ``cluster_partitions.calibration_id``
(calibrated assignment bands: nothing fitted one, no run passed one), ``cluster_backend_validations`` (the GPU
clustering agreement gate was never built; the GPU backend runs unchecked), ``embedding_evaluation_runs`` (nothing
wrote a run, so the promote gate that read it always refused; the gate and its route are removed with it), and the
columns of research seams never built: ``cluster_identities`` ``name_source``, ``anchored_at``, ``anchored_by``,
``promoted_class_id`` (cluster naming, anchoring and promotion to a class), ``assist_loop_runs`` ``preset_config_id``
and ``preset_revision`` (loop presets), ``config_activation_events.by_user_key`` (nothing reads it; the event keeps
``by``). With the bands gone every run and every ingest placement writes a member ``assigned``, so
``cluster_memberships.state`` (its two checks with it) and ``cluster_partitions`` ``n_review`` and ``n_unassigned``
say nothing and go too. The statements: ``src/db/migrations/schema_0099/changes.py``.

``DROP COLUMN`` goes first and takes the key of ``calibration_id`` into ``cluster_calibrations`` with it, so each
``DROP TABLE`` keeps the default ``RESTRICT``; a dropped table takes its indexes, checks, keys, trigger and policy, and
``DROP FUNCTION`` the trigger function left behind. ``DROP COLUMN`` takes every index, check and foreign key involving
the column (the composite keys of ``promoted_class_id`` and the preset pair included) and only marks the column
dropped in the catalogue (no table rewrite). Every statement is ``IF EXISTS`` for the installed catch-up. The
downgrade puts each object back empty as revision 0098 had it; ``state`` comes back ``assigned`` for every row (its
default only while the column is added), and the check that pairs ``unassigned`` with no cluster refuses the
downgrade if a member without a cluster exists.

Official documentation read: PostgreSQL 18 ALTER TABLE (``DROP COLUMN [ IF EXISTS ]``: "Indexes and table constraints
involving the column will be automatically dropped as well"; ``ADD COLUMN`` with a default;
https://www.postgresql.org/docs/18/sql-altertable.html), DROP TABLE ("DROP TABLE always removes any indexes, rules,
triggers, and constraints that exist for the target table"; https://www.postgresql.org/docs/18/sql-droptable.html),
DROP FUNCTION (https://www.postgresql.org/docs/18/sql-dropfunction.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html); Alembic "Operation Reference" (``op.drop_table`` with
``if_exists``, ``op.execute``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0099 import apply


revision = '0099_drop_unbuilt_research'
down_revision = '0098_drop_unused_schema'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
