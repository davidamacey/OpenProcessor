"""Autovacuum and analyze tuning for the hot multi-tenant tables.

Revision ID: 0053_autovacuum_tuning
Revises: 0052_ui_preferences

Lane c-follow2. The server defaults (``autovacuum_vacuum_scale_factor`` 0.2, ``autovacuum_analyze_scale_factor``
0.1) wait for a fifth of a table to be dead before vacuuming and a tenth to change before analysing. On a table
of tens of millions of rows that is millions of dead tuples and stale planner statistics, and one tenant's bulk
change skews the plan of every other tenant. The thresholds are per table and scale with its size, so a smaller
fraction fires sooner (PostgreSQL, Routine Vacuuming, "The Autovacuum Daemon": a table is vacuumed when dead
tuples exceed ``threshold + scale_factor * reltuples``).

* ``photo_state``, ``membership_state``, ``face_state`` (vacuum 0.02, analyze 0.01): one row per photo, album or
  keyword link, or face, rewritten by every fold, favourite, pick, people review and album reorder, and erased
  by tenant on erasure. Highest update/delete churn and the biggest tables, so they are vacuumed at 2 percent
  dead and re-analysed at 1 percent changed.
* ``faces``, ``event_details``, ``entity_state``, ``entity_edges``, ``entity_relations`` (vacuum 0.05, analyze
  0.02): written mostly by appending (ingest, event and graph builds) and rewritten or erased in batches, so
  the dead fraction grows slower; 5 and 2 percent keep statistics fresh after a bulk ingest without a vacuum
  on every small change.

Only the scale factors are set; the base threshold (50 rows), the cost limit and the worker count stay with the
server, which the operator tunes for the host. The statements are ``ALTER TABLE ... SET`` of storage parameters,
a catalogue change that takes a ``SHARE UPDATE EXCLUSIVE`` lock and rewrites nothing. The migration runs as the
owner role; no grant (``MAINTAIN`` or other) goes to the application role, which cannot vacuum or analyse by
hand and does not need to. The downgrade resets the parameters to the server defaults.

Official documentation read: PostgreSQL 18 Routine Vacuuming, "The Autovacuum Daemon"
(https://www.postgresql.org/docs/18/routine-vacuuming.html#AUTOVACUUM), Server Configuration, Automatic
Vacuuming (https://www.postgresql.org/docs/18/runtime-config-autovacuum.html), CREATE TABLE, Storage Parameters
(https://www.postgresql.org/docs/18/sql-createtable.html#SQL-CREATETABLE-STORAGE-PARAMETERS), ALTER TABLE
``SET``/``RESET`` (https://www.postgresql.org/docs/18/sql-altertable.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0053 import apply


revision = '0053_autovacuum_tuning'
down_revision = '0052_ui_preferences'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
