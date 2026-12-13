"""The indexes of revision 0026, each with the statement of INTERFACE section 3 (chapter 8) that needs it.

All are built in the revision's transaction: the tables are new, or the index is on a column this
revision adds. A foreign key that no key leads with has its own index; those are listed last.
"""

from __future__ import annotations

from src.db.migrations.schema_0026.values import COLLECTION_WORDS, COLLECTION_WORDS_WHERE


INDEXES: tuple[str, ...] = (
    # N1 (lane L-N): collections found by typed words; ``@@`` on the same expression. No project column:
    # the statement filters the project after the bitmap scan
    (
        f'CREATE INDEX ix_entity_state_words ON entity_state USING gin ({COLLECTION_WORDS}) '
        f'WHERE {COLLECTION_WORDS_WHERE}'
    ),
    # P1 (lanes L-P, L-M2): the birthdays of a day, WHERE project_id AND birth_month AND birth_day
    (
        'CREATE INDEX ix_person_details_birthday ON person_details '
        '(project_id, birth_month, birth_day) WHERE birth_month IS NOT NULL'
    ),
    # T3 (lane L-M2): when a memory was last surfaced, ORDER BY surfaced_on DESC LIMIT 1
    'CREATE INDEX ix_memory_surfaced_entity ON memory_surfaced (entity_key, surfaced_on DESC)',
    # K1 (lane L-K1): the idempotent upsert of an entry's album, one album per entry
    (
        'CREATE UNIQUE INDEX uq_smart_albums_calendar_event ON smart_albums '
        '(project_id, calendar_event_key) WHERE calendar_event_key IS NOT NULL'
    ),
    # K2 (lane L-K1): the suggestions list and the cap of 50, newest first
    'CREATE INDEX ix_smart_albums_state ON smart_albums (project_id, state, smart_album_key DESC)',
    # erasure of a photo: the overrides that name it
    'CREATE INDEX ix_smart_album_overrides_photo ON smart_album_overrides (photo_key)',
    # foreign keys that no key leads with (15a section 1, "Indexes"): the SET NULL of a deleted calendar
    # entry and the project column of the new tables
    (
        'CREATE INDEX ix_smart_albums_calendar_event_key ON smart_albums (calendar_event_key) '
        'WHERE calendar_event_key IS NOT NULL'
    ),
    'CREATE INDEX ix_person_details_project_id ON person_details (project_id)',
    'CREATE INDEX ix_photo_exposure_project_id ON photo_exposure (project_id)',
    'CREATE INDEX ix_smart_album_overrides_project_id ON smart_album_overrides (project_id)',
)
