"""The library scan queue: ``queue_controls`` accepts ``library_scan``.

Revision ID: 0049_library_scan_queue
Revises: 0048_phone_features

Lane c-queuefair. The whole-library scans (``library_source_scan``, ``library_metadata_scan``,
``library_health``, ``library_path_repair``) move from ``library`` to their own queue ``library_scan``, consumed
by ``library-scan-worker``, so one big library's long scan cannot hold the one slot of the short library jobs of
the others. ``queue_controls.queue`` is a closed list of ``TaskQueues.ALL`` (``ck_queue_controls_queue``); the
list was last widened by 0037, so this revision drops the check and makes it again with the list that ends in
``library_scan``. The table holds one row per held queue (a handful at most), so the swap is instant.

The downgrade first deletes a hold on ``library_scan`` (a flag; the queue does not exist in the 0048 build), then
restores the 0037 list as a valid check.

Official documentation read: PostgreSQL 18 ALTER TABLE, ``ADD table_constraint`` and ``DROP CONSTRAINT``
(https://www.postgresql.org/docs/18/sql-altertable.html); Celery, routing tasks and queues, and the optimizing
guide on long and short tasks (https://docs.celeryq.dev/en/stable/userguide/routing.html,
https://docs.celeryq.dev/en/stable/userguide/optimizing.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0049 import apply


revision = '0049_library_scan_queue'
down_revision = '0048_phone_features'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
