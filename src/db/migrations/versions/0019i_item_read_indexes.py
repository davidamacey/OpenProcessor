"""The indexes of the item list's confidence, detector class and detector confidence walks.

Revision ID: 0019i_item_read_indexes
Revises: 0019h_drop_core_globals

Lane FX-IX2 (chapter 4 gate prerequisite). ``GET /crops`` offers the sorts ``confidence``,
``detector_class_name`` and ``detector_confidence`` in both directions (``CROP_SORT_LABELS``, served to every
list in ``sort_options``). Each key is nullable, so the page reads two segments (``src/db/queries/keyset.py``):
the rows with a value ordered by ``(key, tiebreak)``, then the rows without one ordered by the tiebreak alone.
Above ``T_SORT`` rows a page walks an index, and three reads had none:

* ``confidence`` outside the review queue. ``ix_item_state_review_confidence`` is partial on the review
  predicate, so a query without it cannot use that index. ``ix_item_state_class_confidence`` holds the rows
  with a confidence, keyed ``(project_id, class_confidence, crop_id)``; the walk's ``class_confidence IS NOT
  NULL`` is the index's own predicate. Descending reads it backwards.
* ``detector_class_name``, the same way: ``ix_item_state_detector_class``, keyed ``(project_id,
  detector_class_name, crop_id)`` where the name is present.
* The segment of rows without a value. PostgreSQL does not treat ``col IS NULL`` as an equality that fixes
  the order of the next column, so the null block of a full ``(project_id, col, tiebreak)`` index still ends
  in a top-N sort of every row of the project without a value (the sort the plan test refused). A partial
  index ``WHERE col IS NULL`` keyed ``(project_id, tiebreak)`` gives the order: ``ix_item_state_
  class_confidence_missing`` and ``ix_item_state_detector_class_missing`` (tiebreak ``crop_id``) and
  ``ix_item_state_detector_confidence_missing`` (tiebreak ``item_key``, the order of the descending
  ``ix_item_state_detector_confidence``, read forwards for ``desc`` and backwards for ``asc``).

Write cost: ``item_state`` is rewritten on every label write, and each B-tree adds one entry per rewrite of
a row that satisfies its predicate. The with-value and without-value indexes of one key are complementary, so
a row enters exactly one of each pair: the two pairs cost one entry per row write each, and the detector
confidence's missing index holds only the (rare) rows the detector gave no confidence.

The page of ``label_source`` under a capped total (the fourth FX-IX gate item) gets no index: a filter of
summary keys alone is summed exactly (``exact_total_sql``), so no list issues a capped, guarded read of a lone
``label_source``; the reachable shapes carry another predicate whose own index is the access path.

``item_state`` is filled and ``db-migrate`` runs while the previous ``api`` and workers still serve, so each
index is built with ``CREATE INDEX CONCURRENTLY`` in an autocommit block (``src/db/migrations/concurrent.py``,
the pattern of ``0017d``, ``0017f`` and ``0018c``).

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html), Partial Indexes
(https://www.postgresql.org/docs/18/indexes-partial.html: the planner uses a partial index only when it can
prove the query's WHERE implies the predicate, and ``IS NULL`` / ``IS NOT NULL`` predicates are provable) and
Indexes and ORDER BY (https://www.postgresql.org/docs/18/indexes-ordering.html: an index returns rows in its
column order and, scanned backwards, in the reverse order) and Multicolumn Indexes
(https://www.postgresql.org/docs/18/indexes-multicolumn.html).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0019i_item_read_indexes'
down_revision = '0019h_drop_core_globals'
branch_labels = None
depends_on = None

# name -> (columns, predicate); each comment names the read the index serves
_INDEXES: dict[str, tuple[str, str]] = {
    # GET /crops sort=confidence, the segment with a value, outside the review predicate
    'ix_item_state_class_confidence': (
        '(project_id, class_confidence, crop_id)',
        'class_confidence IS NOT NULL',
    ),
    # the same sort's segment without a value, in crop id order
    'ix_item_state_class_confidence_missing': (
        '(project_id, crop_id)',
        'class_confidence IS NULL',
    ),
    # GET /crops sort=detector_class_name, the segment with a value
    'ix_item_state_detector_class': (
        '(project_id, detector_class_name, crop_id)',
        'detector_class_name IS NOT NULL',
    ),
    # the same sort's segment without a value, in crop id order
    'ix_item_state_detector_class_missing': (
        '(project_id, crop_id)',
        'detector_class_name IS NULL',
    ),
    # GET /crops sort=detector_confidence, the segment without a value, in item key order
    'ix_item_state_detector_confidence_missing': (
        '(project_id, item_key)',
        'detector_confidence IS NULL',
    ),
}


def upgrade() -> None:
    for name, (columns, predicate) in _INDEXES.items():
        build_index(
            name,
            f'CREATE INDEX CONCURRENTLY {name} ON item_state {columns} WHERE {predicate}',
        )


def downgrade() -> None:
    for name in reversed(_INDEXES):
        drop_index(name)
