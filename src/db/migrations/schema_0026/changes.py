"""What revision 0026 changes in tables that exist: columns, their checks, the wider closed lists.

The new closed lists are read from the model constants, so a check and its model cannot differ; the
``*_0020`` and ``*_0019`` lists are what the revisions before left, for the downgrade. Every added column
with a default has a constant default, so PostgreSQL changes the catalogue and rewrites no table.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import closed_set
from src.db.migrations.schema_0019.tables import SMART_ALBUM_KINDS_0019
from src.db.migrations.schema_0020.changes import CONFIG_KINDS_0020, swap_check
from src.db.migrations.schema_0020.tables import MEMORY_KINDS_0020
from src.db.models.library import SMART_ALBUM_KINDS, SMART_ALBUM_MODES, SMART_ALBUM_STATES
from src.db.models.library_advanced import (
    CALENDAR_MATCH_DECIDERS,
    MEMORY_KINDS,
    MEMORY_STAGES,
    TRUST_OFFERS,
)
from src.domain.claim_payloads import NOTE_MAX_CHARS


# the closed list of ``config_documents.kind`` as 0026 made it; ``0031`` widens it (the model's list grows)
CONFIG_KINDS_0026 = (*CONFIG_KINDS_0020, 'memories_ranking')
# the claim kinds 0026 adds; the downgrade removes their catalogue rows
NEW_CLAIM_KINDS = ('entity_note_set', 'person_birth_date_set')

COLUMN_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE entity_state ADD COLUMN note text NULL',
    (
        'ALTER TABLE entity_state ADD CONSTRAINT ck_entity_state_note '
        f'CHECK (note IS NULL OR char_length(note) <= {NOTE_MAX_CHARS})'
    ),
    (
        "ALTER TABLE memory_details ADD COLUMN stage text NOT NULL DEFAULT 'ready', "
        'ADD COLUMN ready_at timestamptz NULL, ADD COLUMN built_at timestamptz NULL, '
        'ADD COLUMN n_new_photos integer NOT NULL DEFAULT 0, ADD COLUMN score_terms jsonb NULL'
    ),
    (
        'ALTER TABLE memory_details ADD CONSTRAINT ck_memory_details_stage '
        f'CHECK ({closed_set("stage", MEMORY_STAGES)})'
    ),
    (
        "ALTER TABLE smart_albums ADD COLUMN state text NOT NULL DEFAULT 'saved', "
        "ADD COLUMN mode text NOT NULL DEFAULT 'sync', ADD COLUMN calendar_event_key bigint NULL "
        'CONSTRAINT fk_smart_albums_calendar_event_key_calendar_events '
        'REFERENCES calendar_events(calendar_event_key) ON DELETE SET NULL'
    ),
    (
        'ALTER TABLE smart_albums ADD CONSTRAINT ck_smart_albums_state '
        f'CHECK ({closed_set("state", SMART_ALBUM_STATES)})'
    ),
    (
        'ALTER TABLE smart_albums ADD CONSTRAINT ck_smart_albums_mode '
        f'CHECK ({closed_set("mode", SMART_ALBUM_MODES)})'
    ),
    (
        'ALTER TABLE calendar_sources ADD COLUMN auto_album_min_photos integer NULL, '
        'ADD COLUMN auto_accept_min_score real NULL, ADD COLUMN trust_offer_dismissed text NULL'
    ),
    (
        'ALTER TABLE calendar_sources ADD CONSTRAINT ck_calendar_sources_auto_album_min_photos '
        'CHECK (auto_album_min_photos IS NULL OR auto_album_min_photos >= 1)'
    ),
    (
        'ALTER TABLE calendar_sources ADD CONSTRAINT ck_calendar_sources_auto_accept_min_score '
        'CHECK (auto_accept_min_score IS NULL OR auto_accept_min_score BETWEEN 0.5 AND 1)'
    ),
    (
        'ALTER TABLE calendar_sources ADD CONSTRAINT ck_calendar_sources_trust_offer_dismissed '
        f'CHECK (trust_offer_dismissed IS NULL OR {closed_set("trust_offer_dismissed", TRUST_OFFERS)})'
    ),
    'ALTER TABLE calendar_matches ADD COLUMN decided_by text NULL, ADD COLUMN decided_at timestamptz NULL',
    (
        'ALTER TABLE calendar_matches ADD CONSTRAINT ck_calendar_matches_decided_by '
        f'CHECK (decided_by IS NULL OR {closed_set("decided_by", CALENDAR_MATCH_DECIDERS)})'
    ),
)

# a column drops its checks, its indexes and its foreign key with it
DOWN_COLUMN_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE calendar_matches DROP COLUMN decided_by, DROP COLUMN decided_at',
    (
        'ALTER TABLE calendar_sources DROP COLUMN auto_album_min_photos, '
        'DROP COLUMN auto_accept_min_score, DROP COLUMN trust_offer_dismissed'
    ),
    'ALTER TABLE smart_albums DROP COLUMN state, DROP COLUMN mode, DROP COLUMN calendar_event_key',
    (
        'ALTER TABLE memory_details DROP COLUMN stage, DROP COLUMN ready_at, DROP COLUMN built_at, '
        'DROP COLUMN n_new_photos, DROP COLUMN score_terms'
    ),
    'ALTER TABLE entity_state DROP COLUMN note',
)

# (table, constraint name, column, the new list, the previous list)
CLOSED_LISTS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ('memory_details', 'kind', 'kind', MEMORY_KINDS, MEMORY_KINDS_0020),
    ('smart_albums', 'kind', 'kind', SMART_ALBUM_KINDS, SMART_ALBUM_KINDS_0019),
    ('config_documents', 'kind', 'kind', CONFIG_KINDS_0026, CONFIG_KINDS_0020),
)


def widen_statements() -> tuple[str, ...]:
    return tuple(s for t, n, c, new, _ in CLOSED_LISTS for s in swap_check(t, n, c, new))


def narrow_statements() -> tuple[str, ...]:
    """The old lists come back ``NOT VALID``: a row of a new value (a rediscover memory, a calendar album,
    a ranking document) is not deleted by a downgrade, and the check holds for every row written since
    (PostgreSQL 18, ALTER TABLE, ``ADD CONSTRAINT ... NOT VALID``)."""
    return tuple(
        s for t, n, c, _, old in CLOSED_LISTS for s in swap_check(t, n, c, old, ' NOT VALID')
    )
