"""``gpu_devices`` is keyed by (``gpu_uuid``, ``host``): one row per card per container.

Revision ID: 0025_gpu_devices_by_host
Revises: 0024_definer_reads

Every GPU container records the cards it sees at start, with its own host name and its own NVML
numbering of them. Two containers that share a card wrote the one row the NVML UUID alone keyed, so
the row's ``host`` and ``nvml_index`` flipped to whichever container wrote last and a reader asking
"the cards of host X" found a card or lost it by timing. The key is now (``gpu_uuid``, ``host``): each
container owns its rows, and a reader that names a host gets that container's numbering.

``gpu_reservations`` stays one row per physical card (``gpu_uuid`` is its primary key: a card has one
holder, whichever container numbers it), so its foreign key to ``gpu_devices`` goes: the key it pointed
at is no longer unique. A reservation still upserts its card's row in the same transaction
(``gpu_reservations.reserve``), and ``delete_stale_gpu_devices`` still spares every card a reservation
names.

``gpu_devices`` holds a few rows per deployment, so the key change under its ``ACCESS EXCLUSIVE`` lock
is short (PostgreSQL 18, ALTER TABLE: https://www.postgresql.org/docs/18/sql-altertable.html); the
owner role's ``lock_timeout`` (``src/db/roles.py``) ends a wait behind a long transaction. A wider key
cannot fail on existing rows. The upsert's conflict target is the new key (INSERT ... ON CONFLICT:
https://www.postgresql.org/docs/18/sql-insert.html#SQL-ON-CONFLICT).

The downgrade keeps the most recently seen row of each card, restores the single-column key and the
foreign key, and drops a reservation whose card has no row.
"""

from __future__ import annotations

from alembic import op


revision = '0025_gpu_devices_by_host'
down_revision = '0024_definer_reads'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        'ALTER TABLE gpu_reservations DROP CONSTRAINT IF EXISTS fk_gpu_reservations_gpu_uuid_gpu_devices'
    )
    op.execute('ALTER TABLE gpu_devices DROP CONSTRAINT pk_gpu_devices')
    op.execute('ALTER TABLE gpu_devices ADD CONSTRAINT pk_gpu_devices PRIMARY KEY (gpu_uuid, host)')


def downgrade() -> None:
    op.execute(
        'DELETE FROM gpu_devices d USING gpu_devices newer WHERE d.gpu_uuid = newer.gpu_uuid '
        'AND (d.seen_at, d.host) < (newer.seen_at, newer.host)'
    )
    op.execute('ALTER TABLE gpu_devices DROP CONSTRAINT pk_gpu_devices')
    op.execute('ALTER TABLE gpu_devices ADD CONSTRAINT pk_gpu_devices PRIMARY KEY (gpu_uuid)')
    op.execute(
        'DELETE FROM gpu_reservations r WHERE NOT EXISTS '
        '(SELECT 1 FROM gpu_devices d WHERE d.gpu_uuid = r.gpu_uuid)'
    )
    op.execute(
        'ALTER TABLE gpu_reservations ADD CONSTRAINT fk_gpu_reservations_gpu_uuid_gpu_devices '
        'FOREIGN KEY (gpu_uuid) REFERENCES gpu_devices (gpu_uuid) ON DELETE RESTRICT'
    )
