"""The objects of revision 0026_memories_calendar (chapter 8, lane B8), written by hand from INTERFACE section 3.

Written out from the interface file, not read from the models or the migration, so a model and a
migration that drift together still fail. ``test_memories8_schema_offline.py`` compares the models and the
rendered revision with these sets; ``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py``
merge them into the whole-schema comparisons and compare the migrated database.
"""

from __future__ import annotations


TABLES = {'person_details', 'memory_surfaced', 'photo_exposure', 'smart_album_overrides'}

# every new table has a project column and a forced row-level-security policy
UNPROTECTED: set[str] = set()

# in the order the migration creates them
CREATION_ORDER = ('memory_surfaced', 'photo_exposure', 'person_details', 'smart_album_overrides')

COLUMNS = {
    'person_details': ('entity_key', 'project_id', 'birth_month', 'birth_day', 'birth_year'),
    'memory_surfaced': (
        'project_id', 'surfaced_on', 'entity_key', 'slot', 'reason', 'years', 'opened_at',
    ),
    'photo_exposure': (
        'photo_key', 'project_id', 'last_shown_at', 'shown_count', 'last_opened_at', 'opened_count',
    ),
    'smart_album_overrides': (
        'smart_album_key', 'photo_key', 'project_id', 'decision', 'created_at',
    ),
}  # fmt: skip

# columns the revision appends to tables that exist, in the order it adds them
ADDED_COLUMNS = {
    'entity_state': ('note',),
    'memory_details': ('stage', 'ready_at', 'built_at', 'n_new_photos', 'score_terms'),
    'smart_albums': ('state', 'mode', 'calendar_event_key'),
    'calendar_sources': ('auto_album_min_photos', 'auto_accept_min_score', 'trust_offer_dismissed'),
    'calendar_matches': ('decided_by', 'decided_at'),
}  # fmt: skip

UNIQUE_CONSTRAINTS: set[str] = set()

# indexes with a WHERE (the statement each serves is in schema_0026/indexes.py)
PARTIAL_INDEXES = {
    'ix_entity_state_words', 'ix_person_details_birthday', 'uq_smart_albums_calendar_event',
    'ix_smart_albums_calendar_event_key',
}  # fmt: skip
PLAIN_INDEXES = {
    'ix_memory_surfaced_entity', 'ix_smart_albums_state', 'ix_smart_album_overrides_photo',
    # foreign keys that no key leads with: the project column of three tables
    'ix_person_details_project_id', 'ix_photo_exposure_project_id',
    'ix_smart_album_overrides_project_id',
}  # fmt: skip
NULLS_NOT_DISTINCT: set[str] = set()

POLICIES = {(t, f'p_{t}_project') for t in TABLES}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null
FOREIGN_KEYS = {(t, 'project_id', 'projects', 'c') for t in TABLES} | {
    ('person_details', 'entity_key', 'entities', 'c'),
    ('memory_surfaced', 'entity_key', 'entities', 'c'),
    ('photo_exposure', 'photo_key', 'photos', 'c'),
    ('smart_album_overrides', 'smart_album_key', 'smart_albums', 'c'),
    ('smart_album_overrides', 'photo_key', 'photos', 'c'),
    ('smart_albums', 'calendar_event_key', 'calendar_events', 'n'),
}

NAMED_CHECKS = {
    'ck_entity_state_note', 'ck_memory_details_stage', 'ck_smart_albums_state',
    'ck_smart_albums_mode', 'ck_calendar_sources_auto_album_min_photos',
    'ck_calendar_sources_auto_accept_min_score', 'ck_calendar_sources_trust_offer_dismissed',
    'ck_calendar_matches_decided_by', 'ck_person_details_birth_month', 'ck_person_details_birth_day',
    'ck_person_details_birth_month_day', 'ck_person_details_birth_year',
    'ck_memory_surfaced_reason', 'ck_smart_album_overrides_decision',
}  # fmt: skip

# (table, check name) -> the whole closed list after 0026, written out: the models' constants must equal it
CLOSED_LISTS = {
    ('memory_details', 'ck_memory_details_kind'): (
        'on_this_day', 'trip', 'event', 'person', 'holiday', 'birthday', 'calendar', 'theme',
        'prompt', 'period', 'rediscover', 'tradition',
    ),
    ('smart_albums', 'ck_smart_albums_kind'): ('smart_album', 'saved_search', 'calendar_album'),
    ('config_documents', 'ck_config_documents_kind'): (
        'prompt_pack', 'region_profile', 'open_vocab_set', 'ingest_profile', 'vlm_endpoint',
        'serving_profile', 'cluster_profile', 'assist_loop_preset', 'near_dup_profile',
        'culling_profile', 'memories_profile', 'meaning_set', 'memories_ranking',
    ),
}  # fmt: skip

# the closed lists as the revisions before 0026 left them (the downgrade restores them)
PREVIOUS_LISTS = {
    ('memory_details', 'ck_memory_details_kind'): (
        'on_this_day', 'trip', 'event', 'person', 'holiday', 'birthday', 'calendar', 'theme',
        'prompt', 'period',
    ),
    ('smart_albums', 'ck_smart_albums_kind'): ('smart_album', 'saved_search'),
    ('config_documents', 'ck_config_documents_kind'): (
        'prompt_pack', 'region_profile', 'open_vocab_set', 'ingest_profile', 'vlm_endpoint',
        'serving_profile', 'cluster_profile', 'assist_loop_preset', 'near_dup_profile',
        'culling_profile', 'memories_profile', 'meaning_set',
    ),
}  # fmt: skip

# closed lists written beside a new column or inside a new table: (table, check name) -> the values
COLUMN_CHECKS = {
    ('memory_details', 'ck_memory_details_stage'): ('draft', 'ready'),
    ('smart_albums', 'ck_smart_albums_state'): ('suggested', 'saved', 'dismissed'),
    ('smart_albums', 'ck_smart_albums_mode'): ('sync', 'add_only'),
    ('calendar_sources', 'ck_calendar_sources_trust_offer_dismissed'): ('disable', 'auto_accept'),
    ('calendar_matches', 'ck_calendar_matches_decided_by'): ('person', 'auto'),
}
TABLE_CHECKS = {
    ('memory_surfaced', 'ck_memory_surfaced_reason'): (
        'new',
        'anniversary',
        'occasion',
        'rediscover',
        'tradition',
        'year_in_review',
    ),
    ('smart_album_overrides', 'ck_smart_album_overrides_decision'): ('added', 'removed'),
}

# the claim kinds the revision adds to the catalogue
CLAIM_KINDS = ('entity_note_set', 'person_birth_date_set')
