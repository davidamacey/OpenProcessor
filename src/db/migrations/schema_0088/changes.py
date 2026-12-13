"""The frozen literals and statements of revision 0088 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What is added (plan 17,
``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` section 8):

* ``camera_clocks``: the seconds a camera body's clock is off, for all of its photos or for a range of their raw
  capture times; one row per segment;
* ``photo_capture.camera_digest``: the digest of the body's key, a stored generated column. The key is the serial when
  the file has one, else the make and model; its digest is what the wire names a body by, so a serial never leaves the
  database. A column and not an expression of the index, because ``md5`` and ``coalesce`` are not leakproof: under the
  forced row-level security the application role cannot use an index condition built of them, and a read of one body
  would scan the library (``docs/performance/rls_and_query_plans.md``);
* ``ix_photo_capture_camera_digest``: the photos of one body in key order, by that column.

The table is empty when it is built. Adding the stored column rewrites ``photo_capture`` once, under the lock the
revision's ``lock_timeout`` bounds (PostgreSQL 18 ALTER TABLE, "Adding a column with a generated stored value",
https://www.postgresql.org/docs/18/sql-altertable.html); the index is built on the filled ``photo_capture`` without blocking writes
(PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently",
https://www.postgresql.org/docs/18/sql-createindex.html). ``NULLS NOT DISTINCT`` on a unique index is PostgreSQL 15 and
later (same page, "unique index").
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, pk


LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""

MAX_OFFSET_SECONDS: Final = 366 * 24 * 60 * 60
"""A clock is never off by more than a year and a day."""

CAMERA_CLOCKS: Final = Table(
    'camera_clocks',
    (
        f'camera_clock_key bigint {IDENTITY}',
        PROJECT,
        'camera_key text NOT NULL',
        'raw_from timestamp NULL',
        'raw_to timestamp NULL',
        'offset_seconds integer NOT NULL',
        'created_by text NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('camera_clock_key'),
        ck(
            'offset',
            f'offset_seconds <> 0 AND offset_seconds BETWEEN -{MAX_OFFSET_SECONDS} AND {MAX_OFFSET_SECONDS}',
        ),
        ck('range', 'raw_from IS NULL OR raw_to IS NULL OR raw_from < raw_to'),
    ),
)
TABLES: Final = (CAMERA_CLOCKS,)

#: One segment per start of a body, the whole-time segment (no start) included; the project leads the key, so the unique
#: index also serves "the segments of a body" and the project's foreign key, and no second index repeats it.
SEGMENT_INDEX: Final = 'uq_camera_clocks_segment'
SEGMENT_INDEX_SQL: Final = (
    f'CREATE UNIQUE INDEX IF NOT EXISTS {SEGMENT_INDEX} ON camera_clocks (project_id, camera_key, raw_from) '
    'NULLS NOT DISTINCT'
)

KEY_SQL: Final = (
    "CASE WHEN camera_serial IS NOT NULL THEN 'serial:' || camera_serial "
    "WHEN camera_model IS NOT NULL THEN 'model:' || coalesce(camera_make, '') || '|' || camera_model END"
)
DIGEST_COLUMN: Final = 'camera_digest'
ADD_DIGEST_COLUMN_SQL: Final = (
    f'ALTER TABLE photo_capture ADD COLUMN IF NOT EXISTS {DIGEST_COLUMN} text '
    f'GENERATED ALWAYS AS (md5({KEY_SQL})) STORED'
)
DROP_DIGEST_COLUMN_SQL: Final = f'ALTER TABLE photo_capture DROP COLUMN IF EXISTS {DIGEST_COLUMN}'
DIGEST_INDEX: Final = 'ix_photo_capture_camera_digest'
DIGEST_INDEX_SQL: Final = (
    f'CREATE INDEX CONCURRENTLY {DIGEST_INDEX} ON photo_capture (project_id, {DIGEST_COLUMN}, photo_key) '
    f'WHERE {DIGEST_COLUMN} IS NOT NULL'
)
