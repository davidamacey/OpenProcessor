"""Values of ``src.db.models.boxes``, ``src.db.models.gallery``, ``src.db.models.library_advanced``, ``src.db.models.region_text`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


AUDIT_SWEEP_STATES: Final = ('done', 'failed')

CALENDAR_ACCOUNT_STATES: Final = ('active', 'needs_reauth', 'disabled')

CALENDAR_MATCH_STATES: Final = ('suggested', 'accepted', 'rejected')

CALENDAR_PROVIDERS: Final = ('google', 'ics_file', 'ics_url', 'caldav')

CANDIDATE_EVIDENCE: Final = ('face', 'context', 'body')

ENTITY_KINDS: Final = (
    'person',
    'place',
    'event',
    'trip',
    'album',
    'keyword',
    'memory',
    'meaning',
    'frequent_place',
    'social_group',
    'holiday',
)

EXCLUSION_DECISIONS: Final = ('forced', 'released')

MEANING_KINDS: Final = ('theme', 'event_kind', 'utility', 'setting')

MEANING_MODES: Final = ('photo', 'group')

MEMORY_ROLES: Final = ('cover', 'key', 'member')

MOODS: Final = ('calm', 'warm', 'upbeat')

READERS: Final = ('ocr', 'vlm', 'vote', 'line_reader')

RENDER_PRESETS: Final = ('landscape_1080p', 'portrait_1080p', 'square_1080p')

RENDER_STATES: Final = ('queued', 'running', 'done', 'failed', 'stale')

RULE_LEVELS: Final = ('show_less', 'block', 'hide')

RULE_SUBJECT_KINDS: Final = (
    'person',
    'class',
    'text',
    'date_range',
    'annual_date',
    'place',
    'album',
)

RUN_TRIGGERS: Final = ('region_pass', 'reread', 'vote', 'library_pass')

TEXT_TIERS: Final = ('confident', 'partial', 'none')

TITLE_SOURCES: Final = ('calendar', 'holiday', 'birthday', 'vlm', 'template')
