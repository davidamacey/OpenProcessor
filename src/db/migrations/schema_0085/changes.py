"""The frozen literals and statements of revision 0085 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What is added (plan 17, ``docs/design/v080_rust/17_culling_and_photo_quality_plan.md``
sections 3.4, 6 and 7):

* ``faces``: ``eyes_open`` (never written) is dropped; ``eyes_closed`` and ``smile`` hold the scores, ``NULL`` for a face
  not judged;
* ``photo_face_traits``: one row per photo the expressions stage ran on, with the counts of its main faces;
* ``photo_focus_grids``: one row per photo, the quantised sharpness of a grid of cells;
* two analyser kinds, and the stack reason ``raw_pair``.

A nullable column without a default is a catalog-only change in PostgreSQL 18
(https://www.postgresql.org/docs/18/sql-altertable.html, "Notes"); a dropped column is a catalogue change as well.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, pk
from src.db.migrations.schema_0082.video import ANALYSER_KINDS_0082


LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""

ANALYSER_KINDS_0085: Final = (*ANALYSER_KINDS_0082, 'face_expressions', 'focus_grid')
STACK_REASONS_0084: Final = ('near_copy', 'edited_copy')
STACK_REASONS_0085: Final = (*STACK_REASONS_0084, 'raw_pair')

PHOTO_FACE_TRAITS: Final = Table(
    'photo_face_traits',
    (
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        PROJECT,
        'analyser_id integer NOT NULL -> analysers(analyser_id)',
        'judged_faces smallint NOT NULL',
        'closed_faces smallint NOT NULL',
        'smiling_faces smallint NOT NULL',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('photo_key'),
        ck('judged', 'judged_faces >= 0'),
        ck('closed', 'closed_faces BETWEEN 0 AND judged_faces'),
        ck('smiling', 'smiling_faces BETWEEN 0 AND judged_faces'),
    ),
)
PHOTO_FOCUS_GRIDS: Final = Table(
    'photo_focus_grids',
    (
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        PROJECT,
        'analyser_id integer NOT NULL -> analysers(analyser_id)',
        'cols smallint NOT NULL',
        'rows smallint NOT NULL',
        'grid bytea NOT NULL',
    ),
    (
        pk('photo_key'),
        ck('size', 'cols BETWEEN 1 AND 32 AND rows BETWEEN 1 AND 32'),
        ck('grid', 'octet_length(grid) = cols * rows'),
    ),
)
TABLES: Final = (PHOTO_FACE_TRAITS, PHOTO_FOCUS_GRIDS)

#: Built with the tables (empty), so not concurrently. The project column's index is the foreign-key index of every
#: project table; the three partial ones serve the library's ``eyes`` and ``smiling`` filters.
INDEXES: Final = (
    'CREATE INDEX IF NOT EXISTS ix_photo_face_traits_project_id ON photo_face_traits (project_id)',
    (
        'CREATE INDEX IF NOT EXISTS ix_photo_face_traits_closed ON photo_face_traits (project_id, photo_key) '
        'WHERE closed_faces > 0'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_photo_face_traits_open ON photo_face_traits (project_id, photo_key) '
        'WHERE judged_faces > 0 AND closed_faces = 0'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_photo_face_traits_smiling ON photo_face_traits (project_id, photo_key) '
        'WHERE smiling_faces > 0'
    ),
    'CREATE INDEX IF NOT EXISTS ix_photo_focus_grids_project_id ON photo_focus_grids (project_id)',
)

SWAP_FACE_COLUMNS: Final = (
    'ALTER TABLE faces DROP COLUMN IF EXISTS eyes_open',
    (
        'ALTER TABLE faces ADD COLUMN IF NOT EXISTS eyes_closed real NULL, '
        'ADD COLUMN IF NOT EXISTS smile real NULL'
    ),
)
FACE_CHECKS: Final = {
    'eyes_closed': 'eyes_closed IS NULL OR eyes_closed BETWEEN 0 AND 1',
    'smile': 'smile IS NULL OR smile BETWEEN 0 AND 1',
}
ADD_FACE_CHECKS: Final = tuple(
    f'ALTER TABLE faces DROP CONSTRAINT IF EXISTS ck_faces_{name}, '
    f'ADD CONSTRAINT ck_faces_{name} CHECK ({expression})'
    for name, expression in FACE_CHECKS.items()
)
RESTORE_FACE_COLUMNS: Final = (
    'ALTER TABLE faces DROP COLUMN IF EXISTS smile, DROP COLUMN IF EXISTS eyes_closed',
    'ALTER TABLE faces ADD COLUMN IF NOT EXISTS eyes_open boolean NULL',
)

#: A raw-pair stack is derived data that reads as an edited copy under the old list (plan 17 section 7: the same rules).
NARROW_REASON_ROWS: Final = (
    "UPDATE near_dup_groups SET reason = 'edited_copy' WHERE reason = 'raw_pair'"
)
