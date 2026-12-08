"""The probe queue: ``queue_controls`` accepts ``gpu_probe``.

Revision ID: 0033_probe_queue
Revises: 0032_understanding_indexes

Chapter S, lane A2. The probe job moves from ``jobs`` to its own queue ``gpu_probe`` (consumed by
``curation-probe-worker`` on the ML image). ``queue_controls.queue`` is a closed list of ``TaskQueues.ALL``
(``ck_queue_controls_queue``); revision 0031 froze its list and said a queue added later widens the check in
its own revision, so this revision drops the check and makes it again with the list that ends in ``gpu_probe``.
The table holds one row per paused queue (a handful at most), so the swap is instant.

The downgrade first deletes a hold on ``gpu_probe`` (a pause row; the queue does not exist in the 0031 build),
then restores the 0031 list as a valid check.

Official documentation read: PostgreSQL 18 ALTER TABLE, ``ADD table_constraint`` and ``DROP CONSTRAINT``
(https://www.postgresql.org/docs/18/sql-altertable.html); Celery, routing tasks, queues and ``-Q``
(https://docs.celeryq.dev/en/stable/userguide/routing.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0031.tables import QUEUE_NAMES_0031


revision = '0033_probe_queue'
down_revision = '0032_understanding_indexes'
branch_labels = None
depends_on = None

QUEUE_NAMES_0033 = (*QUEUE_NAMES_0031, 'gpu_probe')
"""``TaskQueues.ALL`` as 0033 saw it (``tests/storage/test_library9_schema_offline.py`` compares them)."""


def upgrade() -> None:
    for statement in swap_check('queue_controls', 'queue', 'queue', QUEUE_NAMES_0033):
        op.execute(statement)


def downgrade() -> None:
    op.execute("DELETE FROM queue_controls WHERE queue = 'gpu_probe'")
    for statement in swap_check('queue_controls', 'queue', 'queue', QUEUE_NAMES_0031):
        op.execute(statement)
