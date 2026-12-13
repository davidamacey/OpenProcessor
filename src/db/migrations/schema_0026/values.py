"""Values of ``src.db.models.gallery``, ``src.db.models.library``, ``src.db.models.library_advanced``, ``src.db.models.library_memories``, ``src.domain.claim_payloads`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


BIRTH_YEAR_MAX: Final = 2200

BIRTH_YEAR_MIN: Final = 1850

CALENDAR_MATCH_DECIDERS: Final = ('person', 'auto')

COLLECTION_WORDS: Final = "to_tsvector('op_simple', (((coalesce(name, '') || ' ') || coalesce(description, '')) || ' ') || coalesce(note, ''))"

COLLECTION_WORDS_WHERE: Final = "kind IN ('event', 'trip', 'album', 'memory')"

MEMORY_KINDS: Final = (
    'on_this_day',
    'trip',
    'event',
    'person',
    'holiday',
    'birthday',
    'calendar',
    'theme',
    'prompt',
    'period',
    'rediscover',
    'tradition',
    'group',
    'last_seen',
)

MEMORY_STAGES: Final = ('draft', 'ready')

NOTE_MAX_CHARS: Final = 2000

SMART_ALBUM_KINDS: Final = ('smart_album', 'saved_search', 'calendar_album')

SMART_ALBUM_MODES: Final = ('sync', 'add_only')

SMART_ALBUM_STATES: Final = ('suggested', 'saved', 'dismissed')

SURFACE_REASONS: Final = (
    'new',
    'anniversary',
    'occasion',
    'rediscover',
    'tradition',
    'year_in_review',
)

TRUST_OFFERS: Final = ('disable', 'auto_accept')
