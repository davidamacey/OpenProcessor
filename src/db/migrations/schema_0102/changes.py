"""The frozen literals of revision 0102 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What is added (plan 23 card F18a, ``docs/design/v080_rust/23_feature_lane_cards.md``):

* ``photo_machine_captions``: one row per photo the caption job described, ``(project_id, photo_key)`` its key, the
  model's short text, the label of the model that wrote it and the time. It is its own table, never
  ``photo_state.caption``: that column is the person's own text (a claim the fold keeps) and a machine text must never
  share it.

An empty table is built with ``CREATE TABLE`` (nothing to lock) and its index is built with it, so not concurrently.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, pk


LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""

TEXT_MAX: Final = 500
"""The longest caption stored, in characters; the writer cuts at a word below it."""
LABEL_MAX: Final = 200

PHOTO_MACHINE_CAPTIONS: Final = Table(
    'photo_machine_captions',
    (
        PROJECT,
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        'text text NOT NULL',
        'model_label text NOT NULL',
        'made_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('project_id', 'photo_key'),
        ck('text', f'length(text) BETWEEN 1 AND {TEXT_MAX}'),
        ck('model_label', f'length(model_label) BETWEEN 1 AND {LABEL_MAX}'),
    ),
)
TABLES: Final = (PHOTO_MACHINE_CAPTIONS,)

#: The primary key leads with the project, so the project's foreign key needs no index of its own; a deleted photo
#: cascades by ``photo_key``, which the key does not lead with.
INDEXES: Final = (
    (
        'CREATE INDEX IF NOT EXISTS ix_photo_machine_captions_photo_key '
        'ON photo_machine_captions (photo_key)'
    ),
)
