"""What a video's analysis keeps for plate reading and for places (plan 15 sections 4.3 and 4.4).

* ``video_still_boxes`` gains the source ``region`` (a box found inside an object's box), the link to that object's
  box, the folded reading and the generated search keys of that reading;
* ``still_box_texts`` holds the per-reader readings of a still box, general like ``box_texts``;
* ``video_object_tracks`` gains the time and place of a track and its sampled boxes;
* two analyser kinds and the ledger index of the sweep's work list.

Names are written out here, never imported from the live code. The generated keys call ``txt.lookalike_key`` and
``txt.deletion_keys``, which revision 0079 made and granted to the migration role.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, closed_set, pk
from src.db.migrations.schema_0074.changes import ANALYSER_KINDS_NEW


STILL_BOX_SOURCES_0077: Final = ('object', 'pose', 'open_vocab')
STILL_BOX_SOURCES_0080: Final = (*STILL_BOX_SOURCES_0077, 'region')
TEXT_TIERS: Final = ('confident', 'partial', 'none')
STILL_BOX_READERS: Final = ('ocr', 'line_reader')
ANALYSER_KINDS_0079: Final = ANALYSER_KINDS_NEW
ANALYSER_KINDS_0080: Final = (*ANALYSER_KINDS_0079, 'video_track_places', 'video_object_reads')
LEDGER_KINDS: Final = ('video_track_places', 'video_object_reads')

BOXES: Final = 'video_still_boxes'
PARENT_FK: Final = 'fk_video_still_boxes_parent_still_box_key_video_still_boxes'
BOX_CHECKS: Final = {
    'parent': "(source = 'region') = (parent_still_box_key IS NOT NULL)",
    'text_owner': "text IS NULL OR source = 'region'",
    'text_pair': '(text IS NULL) = (text_fold IS NULL)',
    'text_tier': f'text_tier IS NULL OR {closed_set("text_tier", TEXT_TIERS)}',
}
BOX_COLUMNS: Final = (
    'parent_still_box_key bigint NULL',
    'text text NULL',
    'text_fold text NULL',
    'text_tier text NULL',
    'text_choice text NULL',
    'text_disagreement boolean NULL',
    'text_reader text NULL',
    'text_conf_char_min real NULL',
    'text_key text GENERATED ALWAYS AS (txt.lookalike_key(text_fold)) STORED',
    'text_del_keys text[] GENERATED ALWAYS AS (txt.deletion_keys(txt.lookalike_key(text_fold), 2)) STORED',
)
BOX_COLUMN_NAMES: Final = tuple(c.split()[0] for c in BOX_COLUMNS)

#: One statement, so the stored generated columns rewrite the table once (a table of boxes of kept stills that no
#: release has shipped; PostgreSQL 18 ALTER TABLE, "Notes").
ADD_BOX_COLUMNS: Final = f'ALTER TABLE {BOXES} ' + ', '.join(
    f'ADD COLUMN IF NOT EXISTS {c}' for c in BOX_COLUMNS
)
ADD_PARENT_FK: Final = (
    f'ALTER TABLE {BOXES} DROP CONSTRAINT IF EXISTS {PARENT_FK}, ADD CONSTRAINT {PARENT_FK} '
    'FOREIGN KEY (parent_still_box_key) REFERENCES video_still_boxes(still_box_key) ON DELETE CASCADE'
)
ADD_BOX_CHECKS: Final = tuple(
    f'ALTER TABLE {BOXES} DROP CONSTRAINT IF EXISTS ck_{BOXES}_{name}, '
    f'ADD CONSTRAINT ck_{BOXES}_{name} CHECK ({expression})'
    for name, expression in BOX_CHECKS.items()
)
BOX_INDEXES: Final = (
    (
        'CREATE INDEX IF NOT EXISTS ix_video_still_boxes_parent ON video_still_boxes (parent_still_box_key) '
        'WHERE parent_still_box_key IS NOT NULL'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_video_still_boxes_text ON video_still_boxes (project_id, text_fold) '
        'WHERE text_fold IS NOT NULL'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_video_still_boxes_key ON video_still_boxes (project_id, text_key) '
        'WHERE text_key IS NOT NULL'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_video_still_boxes_key_trgm ON video_still_boxes '
        'USING gin (project_id, text_key public.gin_trgm_ops) WHERE text_key IS NOT NULL'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_video_still_boxes_del_keys ON video_still_boxes '
        'USING gin (project_id, text_del_keys) WHERE text_key IS NOT NULL'
    ),
)
#: The region rows are derived data (a follow-up pass makes them again), so the downgrade deletes them with their
#: readings (by cascade) before the list narrows.
DELETE_REGION_ROWS: Final = f"DELETE FROM {BOXES} WHERE source = 'region'"  # nosec B608  constant
DROP_BOX_COLUMNS: Final = f'ALTER TABLE {BOXES} ' + ', '.join(
    f'DROP COLUMN IF EXISTS {name}' for name in reversed(BOX_COLUMN_NAMES)
)

STILL_BOX_TEXTS: Final = Table(
    'still_box_texts',
    (
        'still_box_key bigint NOT NULL -> video_still_boxes(still_box_key) CASCADE',
        'reader text NOT NULL',
        PROJECT,
        'analyser_id integer NOT NULL -> analysers(analyser_id)',
        'text text NULL',
        'text_raw text NULL',
        'confidence real NULL',
        'conf_char_min real NULL',
        'tier text NULL',
        'read_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('still_box_key', 'reader'),
        ck('reader', closed_set('reader', STILL_BOX_READERS)),
        ck('tier', f'tier IS NULL OR {closed_set("tier", TEXT_TIERS)}'),
    ),
)
TEXT_INDEXES: Final = (
    'CREATE INDEX IF NOT EXISTS ix_still_box_texts_project_id ON still_box_texts (project_id)',
    'CREATE INDEX IF NOT EXISTS ix_still_box_texts_read ON still_box_texts (project_id, read_at)',
)

TRACKS: Final = 'video_object_tracks'
TRACK_COLUMNS: Final = (
    'start_utc timestamptz NULL',
    'end_utc timestamptz NULL',
    'start_lat double precision NULL',
    'start_lon double precision NULL',
    'end_lat double precision NULL',
    'end_lon double precision NULL',
    'best_lat double precision NULL',
    'best_lon double precision NULL',
    'path_m real NULL',
    'sample_boxes real[] NULL',
    'best_still_box_key bigint NULL',
)
TRACK_COLUMN_NAMES: Final = tuple(c.split()[0] for c in TRACK_COLUMNS)
BEST_FK: Final = 'fk_video_object_tracks_best_still_box_key_video_still_boxes'
TRACK_CHECKS: Final = {
    'start_position': '(start_lat IS NULL) = (start_lon IS NULL)',
    'end_position': '(end_lat IS NULL) = (end_lon IS NULL)',
    'best_position': '(best_lat IS NULL) = (best_lon IS NULL)',
    'path_m': 'path_m IS NULL OR path_m >= 0',
    'sample_boxes': 'sample_boxes IS NULL OR cardinality(sample_boxes) % 5 = 0',
}
#: All nullable and without a default: catalog-only changes in PostgreSQL 18, no table is rewritten.
ADD_TRACK_COLUMNS: Final = f'ALTER TABLE {TRACKS} ' + ', '.join(
    f'ADD COLUMN IF NOT EXISTS {c}' for c in TRACK_COLUMNS
)
ADD_BEST_FK: Final = (
    f'ALTER TABLE {TRACKS} DROP CONSTRAINT IF EXISTS {BEST_FK}, ADD CONSTRAINT {BEST_FK} '
    'FOREIGN KEY (best_still_box_key) REFERENCES video_still_boxes(still_box_key) ON DELETE SET NULL'
)
ADD_TRACK_CHECKS: Final = tuple(
    f'ALTER TABLE {TRACKS} DROP CONSTRAINT IF EXISTS ck_{TRACKS}_{name}, '
    f'ADD CONSTRAINT ck_{TRACKS}_{name} CHECK ({expression})'
    for name, expression in TRACK_CHECKS.items()
)
TRACK_INDEXES: Final = (
    (
        'CREATE INDEX IF NOT EXISTS ix_video_object_tracks_seen ON video_object_tracks '
        '(project_id, start_utc, photo_key, track_no) WHERE start_utc IS NOT NULL'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_video_object_tracks_place ON video_object_tracks '
        'USING gist (point(best_lon, best_lat)) WHERE best_lat IS NOT NULL'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_video_object_tracks_best ON video_object_tracks (best_still_box_key) '
        'WHERE best_still_box_key IS NOT NULL'
    ),
)
DROP_TRACK_COLUMNS: Final = f'ALTER TABLE {TRACKS} ' + ', '.join(
    f'DROP COLUMN IF EXISTS {name}' for name in reversed(TRACK_COLUMN_NAMES)
)

LEDGER_INDEX: Final = (
    'CREATE INDEX IF NOT EXISTS ix_analysis_ledger_video_done ON analysis_ledger '
    '(project_id, updated_at, photo_key) '
    f"WHERE kind IN ({', '.join(repr(k) for k in LEDGER_KINDS)}) AND state = 'done'"
)
DROP_LEDGER_INDEX: Final = 'DROP INDEX IF EXISTS ix_analysis_ledger_video_done'
