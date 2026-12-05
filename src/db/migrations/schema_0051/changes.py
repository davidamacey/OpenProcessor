"""What revision 0051 changes in tables that exist: three closed lists, ``event_details.away_evidence`` and the
index of located photos.

The lists only grow, so every existing row passes the new check. Each is replaced the way PostgreSQL 18 ALTER TABLE
documents for a big table (https://www.postgresql.org/docs/18/sql-altertable.html): the old check is dropped, the new
one is added ``NOT VALID`` (it checks new rows at once and takes no long scan lock) and then ``VALIDATE CONSTRAINT``
checks the existing rows under a lock that allows reads and writes. Lists are frozen copies (a released revision
never reads a constant that may change).
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import closed_set


AWAY_EVIDENCE_0051 = ('located', 'estimated', 'timezone')

ENTITY_KINDS_0050 = (
    'person', 'place', 'event', 'trip', 'album', 'keyword', 'memory', 'meaning',
)  # fmt: skip
ENTITY_KINDS_0051 = (*ENTITY_KINDS_0050, 'frequent_place', 'social_group', 'holiday')
ANALYSER_KINDS_0050 = (
    'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
    'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
    'raw_label_clustering', 'import', 'renditions', 'face_grouping', 'geocoder',
    'events', 'memories', 'exclusion_sweep', 'text_vote', 'meanings', 'signals',
    'face_drawn', 'face_region_import', 'video_analysis', 'video_tracks', 'video_captions',
    'video_highlight', 'video_objects', 'video_transcript',
)  # fmt: skip
ANALYSER_KINDS_0051 = (*ANALYSER_KINDS_0050, 'graph')
MEMORY_KINDS_0050 = (
    'on_this_day', 'trip', 'event', 'person', 'holiday', 'birthday', 'calendar', 'theme', 'prompt',
    'period', 'rediscover', 'tradition',
)  # fmt: skip
MEMORY_KINDS_0051 = (*MEMORY_KINDS_0050, 'group', 'last_seen')

# (table, constraint name, column, the new list, the previous list)
CLOSED_LISTS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ('entities', 'kind', 'kind', ENTITY_KINDS_0051, ENTITY_KINDS_0050),
    ('analysers', 'kind', 'kind', ANALYSER_KINDS_0051, ANALYSER_KINDS_0050),
    ('memory_details', 'kind', 'kind', MEMORY_KINDS_0051, MEMORY_KINDS_0050),
)


def swap_check(
    table: str, name: str, column: str, values: tuple[str, ...], *, validate: bool = True
) -> tuple[str, ...]:
    """A closed list dropped and made again with ``values``: added ``NOT VALID``, then validated."""
    full = f'ck_{table}_{name}'
    return (
        f'ALTER TABLE {table} DROP CONSTRAINT {full}',
        f'ALTER TABLE {table} ADD CONSTRAINT {full} CHECK ({closed_set(column, values)}) NOT VALID',
        *((f'ALTER TABLE {table} VALIDATE CONSTRAINT {full}',) if validate else ()),
    )


def widen_statements() -> tuple[str, ...]:
    return tuple(s for t, n, c, new, _ in CLOSED_LISTS for s in swap_check(t, n, c, new))


def _quoted(values: tuple[str, ...]) -> str:
    return ', '.join(f"'{v}'" for v in values)


_NEW_ENTITY_KINDS = tuple(k for k in ENTITY_KINDS_0051 if k not in ENTITY_KINDS_0050)
_NEW_MEMORY_KINDS = tuple(k for k in MEMORY_KINDS_0051 if k not in MEMORY_KINDS_0050)


def narrow_statements() -> tuple[str, ...]:
    """The old lists back. The rows of the new kinds are derived and go first: the entities of the new kinds and
    the memories of the new memory kinds (their detail rows follow by cascade). An analyser row is immutable and
    other rows may name it, so its old list returns ``NOT VALID`` (the check holds for every row written since)."""
    return (
        (
            'DELETE FROM entities WHERE entity_key IN (SELECT entity_key FROM memory_details '
            f'WHERE kind IN ({_quoted(_NEW_MEMORY_KINDS)}))'  # nosec B608  constants
        ),
        f'DELETE FROM entities WHERE kind IN ({_quoted(_NEW_ENTITY_KINDS)})',  # nosec B608  constants
        *swap_check('entities', 'kind', 'kind', ENTITY_KINDS_0050),
        *swap_check('memory_details', 'kind', 'kind', MEMORY_KINDS_0050),
        *swap_check('analysers', 'kind', 'kind', ANALYSER_KINDS_0050, validate=False),
    )


COLUMN_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE event_details ADD COLUMN away_evidence text NULL',
    (
        'ALTER TABLE event_details ADD CONSTRAINT ck_event_details_away_evidence '
        f'CHECK (away_evidence IS NULL OR {closed_set("away_evidence", AWAY_EVIDENCE_0051)})'
    ),
)

DROP_COLUMN_STATEMENTS: tuple[str, ...] = ('ALTER TABLE event_details DROP COLUMN away_evidence',)

# G5, G6: the located photos grouped by local date and cell, and the neighbours in time of an event with no
# position of its own. Partial on the located rows (about 1% of a library): built without blocking writes.
LOCATED_INDEX = 'ix_photo_state_located_taken'
LOCATED_INDEX_SQL = (
    f'CREATE INDEX CONCURRENTLY {LOCATED_INDEX} ON photo_state '
    '(project_id, taken_local, photo_key) WHERE lat IS NOT NULL'
)
