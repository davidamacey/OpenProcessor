"""The objects of revision 0020_library_advanced (chapter 5, lane B0a), written by hand from INTERFACE section 3.

Written out from the interface file, not read from the models or the migration, so a model and a
migration that drift together still fail. ``test_library_advanced_schema_offline.py`` compares the models
and the rendered revision with these sets; ``test_schema_matches_plan.py`` and
``test_storage_schema_matches_plan.py`` merge them into the whole-schema comparisons and compare the
migrated database.
"""

from __future__ import annotations


TABLES = {
    'exclusion_rules', 'exclusion_audit', 'photo_exclusions', 'exclusion_candidates',
    'event_details', 'memory_details', 'memory_chapters', 'memory_member_details', 'featured_log',
    'memory_timelines', 'calendar_accounts', 'calendar_sources', 'calendar_events',
    'calendar_matches', 'music_tracks', 'renders', 'render_members', 'identity_text_policies',
    'meaning_details', 'event_meanings',
}  # fmt: skip

# every new table has a project column and a forced row-level-security policy
UNPROTECTED: set[str] = set()

# in the order the migration creates them: a table follows the tables it references
CREATION_ORDER = (
    'exclusion_rules', 'exclusion_audit', 'photo_exclusions', 'exclusion_candidates',
    'event_details', 'memory_details', 'memory_chapters', 'memory_member_details', 'featured_log',
    'memory_timelines', 'calendar_accounts', 'calendar_sources', 'calendar_events',
    'calendar_matches', 'music_tracks', 'renders', 'render_members', 'identity_text_policies',
    'meaning_details', 'event_meanings',
)  # fmt: skip

COLUMNS = {
    'exclusion_rules': (
        'rule_key', 'project_id', 'rule_id', 'subject_kind', 'subject', 'level', 'enabled', 'note',
        'revision', 'created_at', 'updated_at',
    ),
    'exclusion_audit': (
        'audit_key', 'project_id', 'rule_key', 'run_at', 'n_photos_excluded', 'n_candidates',
        'n_reviewed', 'n_pending_faces', 'thresholds', 'face_model', 'sweep_state',
    ),
    'photo_exclusions': ('photo_key', 'project_id', 'rule_key', 'decision'),
    'exclusion_candidates': (
        'candidate_key', 'project_id', 'rule_key', 'photo_key', 'face_key', 'evidence', 'score',
        'created_at',
    ),
    'event_details': (
        'entity_key', 'project_id', 'start_local', 'end_local', 'photo_count', 'centre_lat',
        'centre_lon', 'place_label', 'away_from_home', 'parent_trip_key', 'segmenter_version',
        'analyser_id',
    ),
    'memory_details': (
        'entity_key', 'project_id', 'kind', 'period_start', 'period_end', 'score', 'mood',
        'title_source', 'subtitle', 'reasons', 'generator_version', 'seen_at', 'analyser_id',
    ),
    'memory_chapters': ('entity_key', 'project_id', 'idx', 'title', 'caption'),
    'memory_member_details': (
        'entity_key', 'project_id', 'photo_key', 'chapter_idx', 'position', 'role', 'caption',
        'reasons',
    ),
    'featured_log': ('project_id', 'featured_on', 'photo_key'),
    'memory_timelines': ('entity_key', 'project_id', 'timeline', 'revision'),
    'calendar_accounts': (
        'account_key', 'project_id', 'account_id', 'provider', 'display_name', 'provider_subject',
        'status', 'secret_ciphertext', 'secret_key_id', 'scopes', 'last_sync_at', 'last_error', 'created_at',
    ),
    'calendar_sources': (
        'source_key', 'project_id', 'source_id', 'account_key', 'external_id', 'title', 'enabled',
        'time_zone', 'sync_token', 'full_synced_at', 'instances_from', 'instances_to',
    ),
    'calendar_events': (
        'calendar_event_key', 'project_id', 'calendar_event_id', 'source_key', 'external_id',
        'recurring_event_id', 'original_start', 'recurrence', 'summary', 'description', 'location_text',
        'start_at', 'end_at', 'start_date', 'end_date', 'time_zone', 'event_type', 'status',
        'visibility', 'person_entity_key', 'updated_at',
    ),
    'calendar_matches': (
        'match_key', 'project_id', 'match_id', 'calendar_event_key', 'event_entity_key', 'score',
        'reasons', 'state', 'created_at',
    ),
    'music_tracks': (
        'music_track_key', 'project_id', 'track_id', 'title', 'artist', 'mood', 'licence',
        'licence_url', 'attribution', 'storage_key', 'duration_s', 'bpm', 'beats_key',
        'analysed_at', 'created_at',
    ),
    'renders': (
        'render_key', 'project_id', 'render_id', 'memory_entity_key', 'timeline', 'preset',
        'music_track_key', 'n_photos', 'status', 'job_id', 'output_key', 'duration_s', 'size_bytes',
        'stale_at', 'file_deleted_at', 'created_at',
    ),
    'render_members': ('render_key', 'photo_key', 'project_id'),
    'identity_text_policies': (
        'project_id', 'mode', 'raw_retention_days', 'revision', 'updated_at', 'updated_by',
        'updated_by_user_id',
    ),
    'meaning_details': (
        'entity_key', 'project_id', 'meaning_kind', 'mode', 'active', 'document_revision',
        'updated_at',
    ),
    'event_meanings': (
        'entity_key', 'meaning_entity_key', 'project_id', 'score', 'share', 'analyser_id',
    ),
}  # fmt: skip

# columns the revision appends to tables that exist, in the order it adds them
ADDED_COLUMNS = {
    'box_texts': ('tier', 'run_id', 'vote_id', 'n_frames', 'n_agree'),
    'box_state': (
        'text_frame', 'text_tier', 'text_reader', 'text_reader_version', 'text_conf_char_min',
        'text_frames', 'text_frames_agree', 'text_vote_id',
    ),
    'faces': ('sharpness',),
    'project_settings': ('library',),
    'near_dup_groups': ('auto_top_key',),
}  # fmt: skip

# columns the revision drops (no dead columns: a utility photo is a member of a meaning)
DROPPED_COLUMNS = {'photo_signals': ('aesthetic', 'utility_class')}

# the tables of revision 0007 the revision drops: a vote is box_texts rows
DROPPED_TABLES = ('region_text_consensus_groups', 'region_text_consensus_members')

# bigint identity keys that always generate
IDENTITY_KEYS = {
    'exclusion_rules': 'rule_key', 'exclusion_audit': 'audit_key',
    'exclusion_candidates': 'candidate_key', 'calendar_accounts': 'account_key',
    'calendar_sources': 'source_key', 'calendar_events': 'calendar_event_key',
    'calendar_matches': 'match_key', 'music_tracks': 'music_track_key', 'renders': 'render_key',
}  # fmt: skip

UNIQUE_CONSTRAINTS = {
    'uq_exclusion_rules_rule_id', 'uq_calendar_accounts_account_id',
    'uq_calendar_sources_source_id', 'uq_calendar_sources_account_external',
    'uq_calendar_events_event_id', 'uq_calendar_events_source_external',
    'uq_calendar_matches_match_id', 'uq_calendar_matches_pair', 'uq_music_tracks_track_id',
    'uq_renders_render_id',
}  # fmt: skip

# one rule, many photos: the person predicate reads it; the face is null for a context or body hit
NULLS_NOT_DISTINCT = {'uq_exclusion_candidates_rule_photo_evidence_face'}

# indexes with a WHERE (the query each serves is in schema_0020/indexes.py)
PARTIAL_INDEXES = {
    'ix_box_texts_vote', 'ix_box_texts_readings', 'ix_membership_state_weight',
    'ix_photo_signals_blur',
    'ix_claims_exclusion_rule', 'ix_calendar_events_date', 'ix_calendar_events_recurring',
    'ix_calendar_events_instances', 'uq_calendar_accounts_google_identity',
    'ix_event_details_parent_trip_key',
    'ix_exclusion_candidates_face_key', 'ix_calendar_events_person_entity_key',
    'ix_renders_music_track_key', 'ix_renders_job_id', 'ix_near_dup_groups_auto_top_key',
    'ix_renders_file',
}  # fmt: skip
PLAIN_INDEXES = {
    'ix_photo_exclusions_rule', 'uq_exclusion_candidates_rule_photo_evidence_face',
    'ix_exclusion_candidates_review', 'ix_exclusion_candidates_photo', 'ix_exclusion_audit_rule',
    'ix_event_details_range', 'ix_memory_details_period', 'ix_memory_member_details_photo',
    'ix_featured_log_photo', 'ix_render_members_photo', 'ix_calendar_events_start',
    'ix_renders_memory', 'ix_event_meanings_meaning', 'ix_calendar_matches_event_entity_key',
    # foreign keys that no key leads with: the project column of nine tables
    'ix_exclusion_audit_project_id', 'ix_photo_exclusions_project_id',
    'ix_exclusion_candidates_project_id', 'ix_memory_chapters_project_id',
    'ix_memory_member_details_project_id', 'ix_memory_timelines_project_id',
    'ix_render_members_project_id', 'ix_meaning_details_project_id',
    'ix_event_meanings_project_id',
}  # fmt: skip
# built CONCURRENTLY in their own autocommit blocks, before the revision's transaction (ix_box_texts_vote
# is on a column the revision adds, so it is built in the transaction)
CONCURRENT_INDEXES = (
    'ix_membership_state_weight',
    'ix_photo_signals_blur',
    'ix_claims_exclusion_rule',
    'ix_box_texts_readings',
)

POLICIES = {(t, f'p_{t}_project') for t in TABLES}

_ENTITY_CASCADE = (
    'event_details', 'memory_details', 'memory_chapters', 'memory_member_details',
    'memory_timelines', 'meaning_details', 'event_meanings',
)  # fmt: skip
# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null,
# a no action
FOREIGN_KEYS = (
    {(t, 'project_id', 'projects', 'c') for t in TABLES}
    | {(t, 'entity_key', 'entities', 'c') for t in _ENTITY_CASCADE}
    | {
        ('exclusion_audit', 'rule_key', 'exclusion_rules', 'c'),
        ('photo_exclusions', 'photo_key', 'photos', 'c'),
        ('photo_exclusions', 'rule_key', 'exclusion_rules', 'c'),
        ('exclusion_candidates', 'rule_key', 'exclusion_rules', 'c'),
        ('exclusion_candidates', 'photo_key', 'photos', 'c'),
        ('exclusion_candidates', 'face_key', 'faces', 'c'),
        ('event_details', 'parent_trip_key', 'entities', 'n'),
        ('event_details', 'analyser_id', 'analysers', 'a'),
        ('memory_details', 'analyser_id', 'analysers', 'a'),
        ('memory_member_details', 'photo_key', 'photos', 'c'),
        ('featured_log', 'photo_key', 'photos', 'c'),
        ('calendar_sources', 'account_key', 'calendar_accounts', 'c'),
        ('calendar_events', 'source_key', 'calendar_sources', 'c'),
        ('calendar_events', 'person_entity_key', 'entities', 'n'),
        ('calendar_matches', 'calendar_event_key', 'calendar_events', 'c'),
        ('calendar_matches', 'event_entity_key', 'entities', 'c'),
        ('renders', 'memory_entity_key', 'entities', 'c'),
        ('renders', 'music_track_key', 'music_tracks', 'n'),
        ('renders', 'job_id', 'jobs', 'n'),
        ('render_members', 'render_key', 'renders', 'c'),
        ('render_members', 'photo_key', 'photos', 'c'),
        ('event_meanings', 'meaning_entity_key', 'entities', 'c'),
        ('event_meanings', 'analyser_id', 'analysers', 'a'),
        ('near_dup_groups', 'auto_top_key', 'photos', 'n'),
    }
)

NAMED_CHECKS = {
    'ck_exclusion_rules_subject_kind', 'ck_exclusion_rules_level',
    'ck_exclusion_audit_sweep_state', 'ck_photo_exclusions_decision',
    'ck_exclusion_candidates_evidence', 'ck_memory_details_kind', 'ck_memory_details_mood',
    'ck_memory_details_title_source', 'ck_memory_member_details_role',
    'ck_calendar_accounts_provider', 'ck_calendar_accounts_status', 'ck_calendar_matches_state',
    'ck_music_tracks_mood', 'ck_renders_preset', 'ck_renders_status',
    'ck_identity_text_policies_mode', 'ck_identity_text_policies_raw_retention_days',
    'ck_meaning_details_meaning_kind', 'ck_meaning_details_mode', 'ck_box_texts_tier',
    'ck_box_state_text_tier',
}  # fmt: skip

# (table, check name) -> the whole closed list after 0020, written out: the models' constants must equal it
CLOSED_LISTS = {
    ('box_texts', 'ck_box_texts_reader'): ('ocr', 'vlm', 'vote'),
    ('config_documents', 'ck_config_documents_kind'): (
        'prompt_pack', 'region_profile', 'open_vocab_set', 'ingest_profile', 'vlm_endpoint',
        'serving_profile', 'cluster_profile', 'assist_loop_preset', 'near_dup_profile',
        'culling_profile', 'memories_profile', 'meaning_set',
    ),
    ('analysers', 'ck_analysers_kind'): (
        'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
        'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
        'raw_label_clustering', 'import', 'renditions', 'face_grouping', 'geocoder',
        'events', 'memories', 'exclusion_sweep', 'text_vote', 'meanings', 'signals',
    ),
    ('entities', 'ck_entities_kind'): (
        'person', 'place', 'event', 'trip', 'album', 'keyword', 'memory', 'meaning',
    ),
    ('region_text_runs', 'ck_region_text_runs_trigger'): ('region_pass', 'reread', 'vote'),
    ('project_state', 'ck_project_state_key'): (
        'cluster_refresh', 'region_drain', 'region_dependency_health', 'vlm_external_ack',
        'open_vocab_gate', 'region_text_vote_marker',
    ),
}  # fmt: skip

# closed lists written inside a CREATE TABLE: (table, check name) -> the values
TABLE_CHECKS = {
    ('exclusion_rules', 'ck_exclusion_rules_subject_kind'): (
        'person', 'class', 'text', 'date_range', 'annual_date', 'place', 'album',
    ),
    ('exclusion_rules', 'ck_exclusion_rules_level'): ('show_less', 'block', 'hide'),
    ('exclusion_audit', 'ck_exclusion_audit_sweep_state'): ('done', 'failed'),
    ('photo_exclusions', 'ck_photo_exclusions_decision'): ('forced', 'released'),
    ('exclusion_candidates', 'ck_exclusion_candidates_evidence'): ('face', 'context', 'body'),
    ('memory_details', 'ck_memory_details_kind'): (
        'on_this_day', 'trip', 'event', 'person', 'holiday', 'birthday', 'calendar', 'theme',
        'prompt', 'period',
    ),
    ('memory_details', 'ck_memory_details_mood'): ('calm', 'warm', 'upbeat'),
    ('memory_details', 'ck_memory_details_title_source'): (
        'calendar', 'holiday', 'birthday', 'vlm', 'template',
    ),
    ('memory_member_details', 'ck_memory_member_details_role'): ('cover', 'key', 'member'),
    ('calendar_accounts', 'ck_calendar_accounts_provider'): (
        'google', 'ics_file', 'ics_url', 'caldav',
    ),
    ('calendar_accounts', 'ck_calendar_accounts_status'): ('active', 'needs_reauth', 'disabled'),
    ('calendar_matches', 'ck_calendar_matches_state'): ('suggested', 'accepted', 'rejected'),
    ('music_tracks', 'ck_music_tracks_mood'): ('calm', 'warm', 'upbeat'),
    ('renders', 'ck_renders_preset'): ('landscape_1080p', 'portrait_1080p', 'square_1080p'),
    ('renders', 'ck_renders_status'): ('queued', 'running', 'done', 'failed', 'stale'),
    ('identity_text_policies', 'ck_identity_text_policies_mode'): ('off', 'raw'),
    ('meaning_details', 'ck_meaning_details_meaning_kind'): (
        'theme', 'event_kind', 'utility', 'setting',
    ),
    ('meaning_details', 'ck_meaning_details_mode'): ('photo', 'group'),
}  # fmt: skip

# the claim kinds the revision adds to the catalogue
CLAIM_KINDS = (
    'exclusion_forced', 'exclusion_released', 'stack_pick_set', 'memory_state_set',
    'memory_timeline_set',
)  # fmt: skip
