"""The frozen statements of revision 0087 (the revision file only calls :mod:`apply`).

What is added (plan 17 section 11, card CQ14): the measures a person filters a box by, before labeling or training on it.

* ``detections.exposure_dark`` and ``exposure_bright`` (``real NULL``): the share of the box's pixels at or below the
  dark grey cut and at or above the bright grey cut, from the engine's ``box_exposure`` counts;
* ``ix_detections_exposure`` (project, analyser, the larger of the two shares, item) and ``ix_detections_sharpness``
  (project, analyser, ``blur_lap_var``, item), the two filters' indexes;
* ``region_boxes.sharpness``, ``exposure_dark`` and ``exposure_bright`` (``real NULL``).

A nullable column is added without a rewrite. ``detections`` is a large workspace table, so both indexes are built
with ``CREATE INDEX CONCURRENTLY`` by :func:`src.db.migrations.concurrent.build_index`.
"""

from __future__ import annotations

from typing import Final


LOCK_TIMEOUT: Final = '60s'

EXPOSURE_INDEX: Final = 'ix_detections_exposure'
SHARPNESS_INDEX: Final = 'ix_detections_sharpness'

ADD_COLUMNS: Final = (
    'ALTER TABLE detections ADD COLUMN IF NOT EXISTS exposure_dark real NULL',
    'ALTER TABLE detections ADD COLUMN IF NOT EXISTS exposure_bright real NULL',
    'ALTER TABLE region_boxes ADD COLUMN IF NOT EXISTS sharpness real NULL',
    'ALTER TABLE region_boxes ADD COLUMN IF NOT EXISTS exposure_dark real NULL',
    'ALTER TABLE region_boxes ADD COLUMN IF NOT EXISTS exposure_bright real NULL',
)

CREATE_EXPOSURE_INDEX: Final = (
    f'CREATE INDEX CONCURRENTLY {EXPOSURE_INDEX} ON detections '
    '(project_id, analyser_id, (greatest(exposure_dark, exposure_bright)), item_key)'
)
CREATE_SHARPNESS_INDEX: Final = (
    f'CREATE INDEX CONCURRENTLY {SHARPNESS_INDEX} ON detections '
    '(project_id, analyser_id, blur_lap_var, item_key)'
)

DROP_COLUMNS: Final = (
    'ALTER TABLE region_boxes DROP COLUMN IF EXISTS exposure_bright',
    'ALTER TABLE region_boxes DROP COLUMN IF EXISTS exposure_dark',
    'ALTER TABLE region_boxes DROP COLUMN IF EXISTS sharpness',
    'ALTER TABLE detections DROP COLUMN IF EXISTS exposure_bright',
    'ALTER TABLE detections DROP COLUMN IF EXISTS exposure_dark',
)
