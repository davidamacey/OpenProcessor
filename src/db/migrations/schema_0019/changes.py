"""What revision 0019 changes in tables that exist: columns, closed lists, one primary key, the month view.

The closed lists of the purge kinds, analyser kinds and erasure subjects are the ones v0.7.0 shipped, frozen here
(a released revision never reads a list later code widens; later revisions widen them); the project kinds are in
``values.py``, frozen the same way. The ``PREVIOUS_*`` lists are what the revision before it left, for the downgrade.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import closed_set
from src.db.migrations.schema_0019.values import PROJECT_KINDS


PREVIOUS_ANALYSER_KINDS = (
    'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
    'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
    'raw_label_clustering', 'import', 'renditions',
)  # fmt: skip
# the list 0019 itself sets; later revisions widen the model's, so it is not the model's
ANALYSER_KINDS_0019 = (
    'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
    'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
    'raw_label_clustering', 'import', 'renditions', 'face_grouping', 'geocoder',
)  # fmt: skip
PREVIOUS_PURGE_KINDS = ('faces', 'ocr')
# the list v0.7.0 shipped, frozen here: a released revision never reads a list later code widens
PURGE_KINDS_0019 = ('faces', 'ocr', 'photos', 'person', 'project', 'identity_text')
PREVIOUS_ERASURE_SUBJECT_KINDS = ('photo', 'person', 'project')
# the list 0019 itself sets; 0019h widens it with the purge subjects, so it is not the model's
ERASURE_SUBJECT_KINDS_0019 = (*PREVIOUS_ERASURE_SUBJECT_KINDS, 'identity_text')
PREVIOUS_SPACE_TARGETS = ('item', 'box', 'frame', 'item_text')
# the list 0019 itself sets; 0037 widens the model's with the video frame, so it is not the model's
SPACE_TARGETS_0019 = (*PREVIOUS_SPACE_TARGETS, 'face')

COLUMN_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE projects ADD COLUMN kind text NOT NULL DEFAULT 'workspace'",
    'ALTER TABLE projects ADD COLUMN reserved boolean NOT NULL DEFAULT false',
    'ALTER TABLE photo_files ADD COLUMN recipe jsonb NULL',
    "ALTER TABLE erasure_jobs ADD COLUMN pending_files text[] NOT NULL DEFAULT '{}'",
    (
        'ALTER TABLE photo_capture ADD COLUMN camera_serial text NULL, '
        'ADD COLUMN software text NULL, ADD COLUMN title text NULL, ADD COLUMN caption text NULL, '
        'ADD COLUMN keywords_read text[] NULL, ADD COLUMN gps_speed_mps real NULL, '
        'ADD COLUMN gps_direction_ref text NULL, ADD COLUMN gps_datum text NULL'
    ),
    'ALTER TABLE sum_deltas ADD COLUMN bucket date NULL, ADD COLUMN vis smallint NULL',
)
DROP_COLUMN_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE sum_deltas DROP COLUMN bucket, DROP COLUMN vis',
    (
        'ALTER TABLE photo_capture DROP COLUMN camera_serial, DROP COLUMN software, DROP COLUMN title, '
        'DROP COLUMN caption, DROP COLUMN keywords_read, DROP COLUMN gps_speed_mps, '
        'DROP COLUMN gps_direction_ref, DROP COLUMN gps_datum'
    ),
    'ALTER TABLE erasure_jobs DROP COLUMN pending_files',
    'ALTER TABLE photo_files DROP COLUMN recipe',
    'ALTER TABLE projects DROP COLUMN reserved, DROP COLUMN kind',
)

# (table, constraint name without the ck_<table>_ prefix, column, new list, previous list)
_CLOSED_LISTS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        'analysers',
        'kind',
        'kind',
        ANALYSER_KINDS_0019,
        PREVIOUS_ANALYSER_KINDS,
    ),
    ('privacy_purges', 'kind', 'kind', PURGE_KINDS_0019, PREVIOUS_PURGE_KINDS),
    (
        'erasure_jobs',
        'subject_kind',
        'subject_kind',
        ERASURE_SUBJECT_KINDS_0019,
        PREVIOUS_ERASURE_SUBJECT_KINDS,
    ),
    ('embedding_spaces', 'target', 'target', SPACE_TARGETS_0019, PREVIOUS_SPACE_TARGETS),
)


def _swap(
    table: str, name: str, column: str, values: tuple[str, ...], suffix: str
) -> tuple[str, str]:
    full = f'ck_{table}_{name}'
    return (
        f'ALTER TABLE {table} DROP CONSTRAINT {full}',
        f'ALTER TABLE {table} ADD CONSTRAINT {full} CHECK ({closed_set(column, values)}){suffix}',
    )


def widen_statements() -> tuple[str, ...]:
    """Each closed list dropped and made again with the new values (a wider check holds for every row)."""
    return tuple(s for t, n, c, new, _ in _CLOSED_LISTS for s in _swap(t, n, c, new, ''))


def narrow_statements() -> tuple[str, ...]:
    """The downgrade: the earlier lists, ``NOT VALID`` so rows written since (a face space, a person
    erasure of kind ``identity_text``) do not block going back (ALTER TABLE page, ``NOT VALID``)."""
    return tuple(s for t, n, c, _, old in _CLOSED_LISTS for s in _swap(t, n, c, old, ' NOT VALID'))


PROJECT_KIND_CHECK = f'ALTER TABLE projects ADD CONSTRAINT ck_projects_kind CHECK ({closed_set("kind", PROJECT_KINDS)})'

ENTITY_EDGES_KEY = (
    'ALTER TABLE entity_edges DROP CONSTRAINT pk_entity_edges, ADD CONSTRAINT pk_entity_edges '
    'PRIMARY KEY (entity_key, subject_kind, subject_key, analyser_id)'
)
# a person's grouping, review and prototype edges of one face coexist after the upgrade; the old key
# holds one row per (entity, subject): keep the lowest analyser
ENTITY_EDGES_KEY_DOWN = (
    (
        'DELETE FROM entity_edges a USING entity_edges b WHERE a.entity_key = b.entity_key '
        'AND a.subject_kind = b.subject_kind AND a.subject_key = b.subject_key '
        'AND a.analyser_id > b.analyser_id'
    ),
    (
        'ALTER TABLE entity_edges DROP CONSTRAINT pk_entity_edges, ADD CONSTRAINT pk_entity_edges '
        'PRIMARY KEY (entity_key, subject_kind, subject_key)'
    ),
)

KIND_TIMELINE = 11
VIEW_TIMELINE_NOW = (
    'CREATE VIEW sum_timeline_now WITH (security_invoker = true) AS\n'  # nosec B608  constants, not input
    '  SELECT project_id, bucket, vis, n FROM sum_timeline\n'
    '  UNION ALL\n'
    f'  SELECT project_id, bucket, vis, n FROM sum_deltas WHERE kind = {KIND_TIMELINE}'
)
