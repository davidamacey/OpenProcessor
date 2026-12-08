"""The indexes of revision 0020, each with the query that needs it.

Three sit on tables a library already fills and on columns that exist (``membership_state``,
``photo_signals``, ``claims``) and are built first, concurrently, each in its own autocommit block, so a failed build
leaves nothing but a valid index and the revision can be run again (``src/db/migrations/concurrent.py``).
The rest are on new tables, or on a column this revision adds (``box_texts.vote_id``), and are built in the
revision's transaction. A foreign key that
no key leads with has its own index; the new foreign-key indexes are listed last.
"""

from __future__ import annotations

import re


CONCURRENT_INDEXES: tuple[str, ...] = (
    # L-C7a, statement R7: the best-scoring photos of one meaning, for search
    (
        'CREATE INDEX CONCURRENTLY ix_membership_state_weight ON membership_state '
        "(entity_key, weight DESC, subject_key) WHERE subject_kind = 'photo'"
    ),
    # L-B3: the culling suggestions, photos whose sharpness is below the blur limit
    (
        'CREATE INDEX CONCURRENTLY ix_photo_signals_blur ON photo_signals (project_id, sharpness) '
        'WHERE sharpness IS NOT NULL'
    ),
    # L-B1: the photos of the live decisions that name one rule (the undo of a rule delete)
    (
        "CREATE INDEX CONCURRENTLY ix_claims_exclusion_rule ON claims ((payload ->> 'rule_id')) "
        "WHERE kind IN ('exclusion_forced', 'exclusion_released')"
    ),
    # PT3a: the highest key of a project's readings, the vote sweep's watermark
    # (SELECT max(box_key) FROM box_texts WHERE project_id = :p AND reader <> 'vote')
    (
        'CREATE INDEX CONCURRENTLY ix_box_texts_readings ON box_texts (project_id, box_key) '
        "WHERE reader <> 'vote'"
    ),
)

INDEXES: tuple[str, ...] = (
    # PT2: the members of one vote, WHERE project_id AND vote_id = :vote (on a column this revision adds,
    # so it is built here: the ALTER TABLE of the column already holds the table's lock)
    ('CREATE INDEX ix_box_texts_vote ON box_texts (project_id, vote_id) WHERE vote_id IS NOT NULL'),
    # L-B1: the per-rule coverage counts
    'CREATE INDEX ix_photo_exclusions_rule ON photo_exclusions (rule_key, decision)',
    # L-B2, L-B5: one rule, many photos (the person predicate); a candidate is one per rule, photo, evidence, face
    (
        'CREATE UNIQUE INDEX uq_exclusion_candidates_rule_photo_evidence_face ON exclusion_candidates '
        '(rule_key, photo_key, evidence, face_key) NULLS NOT DISTINCT'
    ),
    # L-B2: the review list of one rule, best score first, keyset on candidate_key
    (
        'CREATE INDEX ix_exclusion_candidates_review ON exclusion_candidates '
        '(rule_key, score DESC, candidate_key)'
    ),
    # the foreign key to the photo and erasure
    'CREATE INDEX ix_exclusion_candidates_photo ON exclusion_candidates (photo_key)',
    # L-B1: the latest audit of each rule, and the cascade from exclusion_rules
    'CREATE INDEX ix_exclusion_audit_rule ON exclusion_audit (rule_key, run_at DESC, audit_key DESC)',
    # L-C1: the events list, newest start first, keyset; L-C2b: the matching window; L-C3a: memory candidates
    (
        'CREATE INDEX ix_event_details_range ON event_details '
        '(project_id, start_local DESC, entity_key DESC)'
    ),
    # L-C3a: the memories list, newest period first, keyset
    (
        'CREATE INDEX ix_memory_details_period ON memory_details '
        '(project_id, period_start DESC, entity_key DESC)'
    ),
    # erasure of a photo
    'CREATE INDEX ix_memory_member_details_photo ON memory_member_details (photo_key)',
    'CREATE INDEX ix_featured_log_photo ON featured_log (photo_key)',
    'CREATE INDEX ix_render_members_photo ON render_members (photo_key)',
    # L-C2a, L-C2b: the window reads of GET calendar/events and of the matching
    'CREATE INDEX ix_calendar_events_start ON calendar_events (project_id, start_at)',
    (
        'CREATE INDEX ix_calendar_events_date ON calendar_events (project_id, start_date) '
        'WHERE start_date IS NOT NULL'
    ),
    # L-C2a: the recurring entries (masters with a rule) of one calendar, whose occurrences the sync lists
    # again when the library's window widens; WHERE project_id AND source_key = :source AND recurrence IS
    # NOT NULL, a handful of rows beside every entry of a library
    (
        'CREATE INDEX ix_calendar_events_recurring ON calendar_events '
        '(project_id, calendar_event_key) WHERE recurrence IS NOT NULL'
    ),
    # L-C2a: the occurrences of one recurring entry, WHERE source_key = :source AND recurring_event_id =
    # ANY(:masters): the delete of a recurring entry's occurrences (a deleted master, or ones Google no
    # longer lists)
    (
        'CREATE INDEX ix_calendar_events_instances ON calendar_events '
        '(source_key, recurring_event_id) WHERE recurring_event_id IS NOT NULL'
    ),
    # L-C2a: one Google account per OpenID subject in a project, the key of a sign-in's INSERT ... ON CONFLICT,
    # so two sign-ins at once make one row; WHERE provider = 'google' AND provider_subject = :sub AND project_id = :p.
    # The subject leads so the deployment-wide check "does another account hold this person's grant" (a revoke
    # at Google ends every project's grant of that person) reads it too: WHERE provider = 'google' AND provider_subject = :sub
    (
        'CREATE UNIQUE INDEX uq_calendar_accounts_google_identity ON calendar_accounts '
        "(provider_subject, project_id) WHERE provider = 'google'"
    ),
    # L-C4b: the renders of a memory, newest first
    'CREATE INDEX ix_renders_memory ON renders (memory_entity_key, render_key DESC)',
    # L-C4b: the render sweep's keyset walk over the done renders that still have a file:
    # WHERE project_id = :p AND status = 'done' AND file_deleted_at IS NULL AND render_key > :after ORDER BY render_key
    (
        'CREATE INDEX ix_renders_file ON renders (project_id, render_key) '
        "WHERE status = 'done' AND file_deleted_at IS NULL"
    ),
    # L-C7a, L-C3a, L-C3b: the foreign key and the erasure of a meaning
    'CREATE INDEX ix_event_meanings_meaning ON event_meanings (meaning_entity_key)',
    # foreign keys that no key leads with (15a section 1, "Indexes")
    'CREATE INDEX ix_event_details_parent_trip_key ON event_details (parent_trip_key) WHERE parent_trip_key IS NOT NULL',
    'CREATE INDEX ix_exclusion_candidates_face_key ON exclusion_candidates (face_key) WHERE face_key IS NOT NULL',
    'CREATE INDEX ix_calendar_events_person_entity_key ON calendar_events (person_entity_key) WHERE person_entity_key IS NOT NULL',
    'CREATE INDEX ix_calendar_matches_event_entity_key ON calendar_matches (event_entity_key)',
    'CREATE INDEX ix_renders_music_track_key ON renders (music_track_key) WHERE music_track_key IS NOT NULL',
    'CREATE INDEX ix_renders_job_id ON renders (job_id) WHERE job_id IS NOT NULL',
    'CREATE INDEX ix_near_dup_groups_auto_top_key ON near_dup_groups (auto_top_key) WHERE auto_top_key IS NOT NULL',
    *(
        f'CREATE INDEX ix_{table}_project_id ON {table} (project_id)'
        for table in (
            'exclusion_audit',
            'photo_exclusions',
            'exclusion_candidates',
            'memory_chapters',
            'memory_member_details',
            'memory_timelines',
            'render_members',
            'meaning_details',
            'event_meanings',
        )
    ),
)

_NAME = re.compile(r'CREATE (?:UNIQUE )?INDEX (?:CONCURRENTLY )?(\w+) ON (\w+) ')


def index_name(statement: str) -> str:
    match = _NAME.match(statement)
    if match is None:
        raise ValueError(f'not a CREATE INDEX statement: {statement}')
    return match[1]
