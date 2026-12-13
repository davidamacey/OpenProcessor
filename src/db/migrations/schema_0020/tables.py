"""The tables of revision 0020: curate, create, calendar, music, text policy and meanings.

Every table has ``project_id`` and the row-level-security policy of ``schema_0010``. A table is listed
after the tables it references. Closed lists are the ones frozen in ``values.py`` (the model constants as v0.7.0 had them). The text policy's two modes are written out below: the live constant was renamed with
the feature, and a released revision keeps its own list.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq
from src.db.migrations.schema_0020.values import (
    AUDIT_SWEEP_STATES,
    CALENDAR_ACCOUNT_STATES,
    CALENDAR_MATCH_STATES,
    CALENDAR_PROVIDERS,
    CANDIDATE_EVIDENCE,
    EXCLUSION_DECISIONS,
    MEANING_KINDS,
    MEANING_MODES,
    MEMORY_ROLES,
    MOODS,
    RENDER_PRESETS,
    RENDER_STATES,
    RULE_LEVELS,
    RULE_SUBJECT_KINDS,
    TITLE_SOURCES,
)


# the closed list as 0020 made it; ``0026`` widens it (the model's list grows with the chapters)
MEMORY_KINDS_0020 = (
    'on_this_day', 'trip', 'event', 'person', 'holiday', 'birthday', 'calendar', 'theme', 'prompt',
    'period',
)  # fmt: skip

_ENTITY = 'bigint NOT NULL -> entities(entity_key) CASCADE'
_PHOTO = 'bigint NOT NULL -> photos(photo_key) CASCADE'
_ANALYSER = 'integer NOT NULL -> analysers(analyser_id)'
_NULLABLE_MOOD = 'mood IS NULL OR '

EXCLUSION_RULES = Table(
    'exclusion_rules',
    (
        f'rule_key bigint {IDENTITY}',
        PROJECT,
        'rule_id uuid NOT NULL DEFAULT uuidv7()',
        'subject_kind text NOT NULL',
        'subject jsonb NOT NULL',
        'level text NOT NULL',
        'enabled boolean NOT NULL DEFAULT true',
        'note text NULL',
        'revision bigint NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('rule_key'),
        uq('uq_exclusion_rules_rule_id', 'project_id', 'rule_id'),
        ck('subject_kind', closed_set('subject_kind', RULE_SUBJECT_KINDS)),
        ck('level', closed_set('level', RULE_LEVELS)),
    ),
)

EXCLUSION_AUDIT = Table(
    'exclusion_audit',
    (
        f'audit_key bigint {IDENTITY}',
        PROJECT,
        'rule_key bigint NOT NULL -> exclusion_rules(rule_key) CASCADE',
        'run_at timestamptz NOT NULL DEFAULT now()',
        'n_photos_excluded integer NOT NULL',
        'n_candidates integer NOT NULL',
        'n_reviewed integer NOT NULL',
        'n_pending_faces integer NOT NULL',
        'thresholds jsonb NOT NULL',
        'face_model text NULL',
        'sweep_state text NOT NULL',
    ),
    (pk('audit_key'), ck('sweep_state', closed_set('sweep_state', AUDIT_SWEEP_STATES))),
)

PHOTO_EXCLUSIONS = Table(
    'photo_exclusions',
    (
        f'photo_key {_PHOTO}',
        PROJECT,
        'rule_key bigint NOT NULL -> exclusion_rules(rule_key) CASCADE',
        'decision text NOT NULL',
    ),
    (pk('photo_key', 'rule_key'), ck('decision', closed_set('decision', EXCLUSION_DECISIONS))),
)

EXCLUSION_CANDIDATES = Table(
    'exclusion_candidates',
    (
        f'candidate_key bigint {IDENTITY}',
        PROJECT,
        'rule_key bigint NOT NULL -> exclusion_rules(rule_key) CASCADE',
        f'photo_key {_PHOTO}',
        'face_key bigint NULL -> faces(face_key) CASCADE',
        'evidence text NOT NULL',
        'score real NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('candidate_key'), ck('evidence', closed_set('evidence', CANDIDATE_EVIDENCE))),
)

EVENT_DETAILS = Table(
    'event_details',
    (
        f'entity_key {_ENTITY}',
        PROJECT,
        'start_local timestamp NOT NULL',
        'end_local timestamp NOT NULL',
        'photo_count integer NOT NULL',
        'centre_lat real NULL',
        'centre_lon real NULL',
        'place_label text NULL',
        'away_from_home boolean NOT NULL',
        'parent_trip_key bigint NULL -> entities(entity_key) SET NULL',
        'segmenter_version text NOT NULL',
        f'analyser_id {_ANALYSER}',
    ),
    (pk('entity_key'),),
)

MEMORY_DETAILS = Table(
    'memory_details',
    (
        f'entity_key {_ENTITY}',
        PROJECT,
        'kind text NOT NULL',
        'period_start date NOT NULL',
        'period_end date NOT NULL',
        'score real NOT NULL',
        'mood text NULL',
        'title_source text NOT NULL',
        'subtitle text NULL',
        'reasons jsonb NOT NULL',
        'generator_version text NOT NULL',
        'seen_at timestamptz NULL',
        f'analyser_id {_ANALYSER}',
    ),
    (
        pk('entity_key'),
        ck('kind', closed_set('kind', MEMORY_KINDS_0020)),
        ck('mood', _NULLABLE_MOOD + closed_set('mood', MOODS)),
        ck('title_source', closed_set('title_source', TITLE_SOURCES)),
    ),
)

MEMORY_CHAPTERS = Table(
    'memory_chapters',
    (
        f'entity_key {_ENTITY}',
        PROJECT,
        'idx smallint NOT NULL',
        'title text NOT NULL',
        'caption text NULL',
    ),
    (pk('entity_key', 'idx'),),
)

MEMORY_MEMBER_DETAILS = Table(
    'memory_member_details',
    (
        f'entity_key {_ENTITY}',
        PROJECT,
        f'photo_key {_PHOTO}',
        'chapter_idx smallint NOT NULL',
        'position integer NOT NULL',
        'role text NOT NULL',
        'caption text NULL',
        'reasons jsonb NOT NULL',
    ),
    (pk('entity_key', 'photo_key'), ck('role', closed_set('role', MEMORY_ROLES))),
)

FEATURED_LOG = Table(
    'featured_log',
    (PROJECT, 'featured_on date NOT NULL', f'photo_key {_PHOTO}'),
    (pk('project_id', 'featured_on', 'photo_key'),),
)

MEMORY_TIMELINES = Table(
    'memory_timelines',
    (f'entity_key {_ENTITY}', PROJECT, 'timeline jsonb NOT NULL', 'revision bigint NOT NULL'),
    (pk('entity_key'),),
)

CALENDAR_ACCOUNTS = Table(
    'calendar_accounts',
    (
        f'account_key bigint {IDENTITY}',
        PROJECT,
        'account_id uuid NOT NULL DEFAULT uuidv7()',
        'provider text NOT NULL',
        'display_name text NOT NULL',
        'provider_subject text NULL',
        'status text NOT NULL',
        'secret_ciphertext bytea NULL',
        'secret_key_id text NULL',
        "scopes text[] NOT NULL DEFAULT '{}'",
        'last_sync_at timestamptz NULL',
        'last_error text NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('account_key'),
        uq('uq_calendar_accounts_account_id', 'project_id', 'account_id'),
        ck('provider', closed_set('provider', CALENDAR_PROVIDERS)),
        ck('status', closed_set('status', CALENDAR_ACCOUNT_STATES)),
    ),
)

CALENDAR_SOURCES = Table(
    'calendar_sources',
    (
        f'source_key bigint {IDENTITY}',
        PROJECT,
        'source_id uuid NOT NULL DEFAULT uuidv7()',
        'account_key bigint NOT NULL -> calendar_accounts(account_key) CASCADE',
        'external_id text NOT NULL',
        'title text NOT NULL',
        'enabled boolean NOT NULL DEFAULT true',
        'time_zone text NOT NULL',
        'sync_token text NULL',
        'full_synced_at timestamptz NULL',
        'instances_from timestamptz NULL',
        'instances_to timestamptz NULL',
    ),
    (
        pk('source_key'),
        uq('uq_calendar_sources_source_id', 'project_id', 'source_id'),
        uq('uq_calendar_sources_account_external', 'account_key', 'external_id'),
    ),
)

CALENDAR_EVENTS = Table(
    'calendar_events',
    (
        f'calendar_event_key bigint {IDENTITY}',
        PROJECT,
        'calendar_event_id uuid NOT NULL DEFAULT uuidv7()',
        'source_key bigint NOT NULL -> calendar_sources(source_key) CASCADE',
        'external_id text NOT NULL',
        'recurring_event_id text NULL',
        'original_start timestamptz NULL',
        'recurrence text[] NULL',
        'summary text NOT NULL',
        'description text NULL',
        'location_text text NULL',
        'start_at timestamptz NULL',
        'end_at timestamptz NULL',
        'start_date date NULL',
        'end_date date NULL',
        'time_zone text NOT NULL',
        'event_type text NOT NULL',
        'status text NOT NULL',
        'visibility text NOT NULL',
        'person_entity_key bigint NULL -> entities(entity_key) SET NULL',
        'updated_at timestamptz NOT NULL',
    ),
    (
        pk('calendar_event_key'),
        uq('uq_calendar_events_event_id', 'project_id', 'calendar_event_id'),
        uq('uq_calendar_events_source_external', 'source_key', 'external_id'),
    ),
)

CALENDAR_MATCHES = Table(
    'calendar_matches',
    (
        f'match_key bigint {IDENTITY}',
        PROJECT,
        'match_id uuid NOT NULL DEFAULT uuidv7()',
        'calendar_event_key bigint NOT NULL -> calendar_events(calendar_event_key) CASCADE',
        f'event_entity_key {_ENTITY}',
        'score real NOT NULL',
        'reasons jsonb NOT NULL',
        'state text NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('match_key'),
        uq('uq_calendar_matches_match_id', 'project_id', 'match_id'),
        uq('uq_calendar_matches_pair', 'calendar_event_key', 'event_entity_key'),
        ck('state', closed_set('state', CALENDAR_MATCH_STATES)),
    ),
)

MUSIC_TRACKS = Table(
    'music_tracks',
    (
        f'music_track_key bigint {IDENTITY}',
        PROJECT,
        'track_id uuid NOT NULL DEFAULT uuidv7()',
        'title text NOT NULL',
        'artist text NOT NULL',
        'mood text NULL',
        'licence text NOT NULL',
        'licence_url text NOT NULL',
        'attribution text NULL',
        'storage_key text NOT NULL',
        'duration_s real NOT NULL',
        'bpm real NULL',
        'beats_key text NULL',
        'analysed_at timestamptz NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('music_track_key'),
        uq('uq_music_tracks_track_id', 'project_id', 'track_id'),
        ck('mood', _NULLABLE_MOOD + closed_set('mood', MOODS)),
    ),
)

RENDERS = Table(
    'renders',
    (
        f'render_key bigint {IDENTITY}',
        PROJECT,
        'render_id uuid NOT NULL DEFAULT uuidv7()',
        f'memory_entity_key {_ENTITY}',
        'timeline jsonb NOT NULL',
        'preset text NOT NULL',
        'music_track_key bigint NULL -> music_tracks(music_track_key) SET NULL',
        'n_photos integer NOT NULL',
        'status text NOT NULL',
        'job_id uuid NULL -> jobs(id) SET NULL',
        'output_key text NULL',
        'duration_s real NULL',
        'size_bytes bigint NULL',
        'stale_at timestamptz NULL',
        'file_deleted_at timestamptz NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('render_key'),
        uq('uq_renders_render_id', 'project_id', 'render_id'),
        ck('preset', closed_set('preset', RENDER_PRESETS)),
        ck('status', closed_set('status', RENDER_STATES)),
    ),
)

RENDER_MEMBERS = Table(
    'render_members',
    (
        'render_key bigint NOT NULL -> renders(render_key) CASCADE',
        f'photo_key {_PHOTO}',
        PROJECT,
    ),
    (pk('render_key', 'photo_key'),),
)

IDENTITY_TEXT_MODES: Final = ('off', 'raw')

IDENTITY_TEXT_POLICIES = Table(
    'identity_text_policies',
    (
        PROJECT,
        'mode text NOT NULL',
        'raw_retention_days integer NULL',
        'revision bigint NOT NULL DEFAULT 1',
        'updated_at timestamptz NOT NULL DEFAULT now()',
        'updated_by text NOT NULL',
        'updated_by_user_id uuid NULL',
    ),
    (
        pk('project_id'),
        ck('mode', closed_set('mode', IDENTITY_TEXT_MODES)),
        ck('raw_retention_days', 'raw_retention_days IS NULL OR raw_retention_days >= 1'),
    ),
)

MEANING_DETAILS = Table(
    'meaning_details',
    (
        f'entity_key {_ENTITY}',
        PROJECT,
        'meaning_kind text NOT NULL',
        'mode text NOT NULL',
        'active boolean NOT NULL DEFAULT true',
        'document_revision bigint NOT NULL',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('entity_key'),
        ck('meaning_kind', closed_set('meaning_kind', MEANING_KINDS)),
        ck('mode', closed_set('mode', MEANING_MODES)),
    ),
)

EVENT_MEANINGS = Table(
    'event_meanings',
    (
        f'entity_key {_ENTITY}',
        f'meaning_entity_key {_ENTITY}',
        PROJECT,
        'score real NOT NULL',
        'share real NULL',
        f'analyser_id {_ANALYSER}',
    ),
    (pk('entity_key', 'meaning_entity_key'),),
)

TABLES: tuple[Table, ...] = (
    EXCLUSION_RULES,
    EXCLUSION_AUDIT,
    PHOTO_EXCLUSIONS,
    EXCLUSION_CANDIDATES,
    EVENT_DETAILS,
    MEMORY_DETAILS,
    MEMORY_CHAPTERS,
    MEMORY_MEMBER_DETAILS,
    FEATURED_LOG,
    MEMORY_TIMELINES,
    CALENDAR_ACCOUNTS,
    CALENDAR_SOURCES,
    CALENDAR_EVENTS,
    CALENDAR_MATCHES,
    MUSIC_TRACKS,
    RENDERS,
    RENDER_MEMBERS,
    IDENTITY_TEXT_POLICIES,
    MEANING_DETAILS,
    EVENT_MEANINGS,
)
