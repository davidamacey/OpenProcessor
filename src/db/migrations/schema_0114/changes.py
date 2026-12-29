"""The frozen literals and statements of revision 0114 (the revision file only calls :mod:`apply`), written out here
and never imported from the live code: a released revision must keep doing what it did.

A nullable column and a ``CHECK`` added ``NOT VALID`` change a big table without a rewrite or a scan; the ``ADD
CONSTRAINT`` holds ``ACCESS EXCLUSIVE`` on ``detections`` until its transaction ends, so the ``VALIDATE CONSTRAINT``
(``SHARE UPDATE EXCLUSIVE``: reads and writes go on) runs after the DDL committed
(https://www.postgresql.org/docs/18/sql-altertable.html), as in ``0078_pose_and_prompt_stages``.

A stored ``processing`` document must hold every stored stage (the shape check of a stored choice is exact), so the
stage ``obb`` is added, off, to each object-shaped document; the settings revision rises, so a client holding the old
document is told to read again. Both statements leave a document that needs no change untouched, so the revision may
be replayed.
"""

from __future__ import annotations

from typing import Final


CHECK: Final = 'ck_detections_obb'
LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve, so
a lock that cannot be had fails the upgrade (which can be run again) instead of stalling the deployment."""

ADD_COLUMN: Final = (
    'ALTER TABLE detections ADD COLUMN IF NOT EXISTS obb real[] NULL',
    f'ALTER TABLE detections DROP CONSTRAINT IF EXISTS {CHECK}',
    (
        f'ALTER TABLE detections ADD CONSTRAINT {CHECK} '
        'CHECK (obb IS NULL OR cardinality(obb) = 8) NOT VALID'
    ),
)
VALIDATE: Final = f'ALTER TABLE detections VALIDATE CONSTRAINT {CHECK}'
DROP_COLUMN: Final = (
    f'ALTER TABLE detections DROP CONSTRAINT IF EXISTS {CHECK}',
    'ALTER TABLE detections DROP COLUMN IF EXISTS obb',
)

STAGE_UP: Final = """
UPDATE project_settings SET
    processing = jsonb_set(processing, '{stages,obb}', 'false'::jsonb, true),
    revision = revision + 1
WHERE jsonb_typeof(processing) = 'object'
  AND jsonb_typeof(processing -> 'stages') = 'object'
  AND NOT (processing -> 'stages' ? 'obb')
"""
STAGE_DOWN: Final = """
UPDATE project_settings SET
    processing = jsonb_set(processing, '{stages}', (processing -> 'stages') - 'obb'),
    revision = revision + 1
WHERE jsonb_typeof(processing) = 'object'
  AND jsonb_typeof(processing -> 'stages') = 'object'
  AND processing -> 'stages' ? 'obb'
"""
