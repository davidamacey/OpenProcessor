"""Plans of the chapter 5 statements that read an index of revision 0020 (pending the wave run: PostgreSQL 18).

Each statement below is the query a chapter 5 lane runs and each index is the one revision
``0020_library_advanced`` made for it (``schema_0020/indexes.py``): the plan must name that index and hold
no sequential scan of its table. The planner keeps its defaults. The rows are written by
``generate_series``, one statement per table, with the foreign-key triggers off (the rows are consistent),
for a project and a neighbour that holds as many, then every table is analysed. A foreign-key index that
serves a cascade and no query is listed apart, and a test names the index of every other index of the
revision.
"""

from __future__ import annotations

import uuid
from typing import Any

import _library_advanced_plan as plan
import psycopg
import pytest
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import Statement, check
from _storage_seed import analyser

from src.db.migrations.schema_0020 import indexes
from src.db.queries.library_filter.exclusions import LIVE_DECISION_PHOTOS_SQL


pytestmark = pytest.mark.db

ROWS = 30_000
RULES = 20
KEY_LIST = list(range(10, 40))
# (index or key, table, statement with %(p)s the project, %(rule)s a rule key, %(keys)s photo keys)
CASES: tuple[tuple[str, str, str], ...] = (
    (
        'ix_photo_exclusions_rule',
        'photo_exclusions',
        'SELECT decision, count(*) FROM photo_exclusions WHERE rule_key = %(rule)s GROUP BY decision',
    ),
    (
        'ix_exclusion_candidates_review',
        'exclusion_candidates',
        ('SELECT candidate_key FROM exclusion_candidates WHERE rule_key = %(rule)s '
        'ORDER BY score DESC, candidate_key LIMIT 50'),
    ),
    (
        'uq_exclusion_candidates_rule_photo_evidence_face',
        'exclusion_candidates',
        # the upsert of a sweep: the unique key is the conflict arbiter
        ('INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, face_key, evidence, score) '
        "VALUES (%(p)s, %(rule)s, %(photo)s, %(photo)s, 'face', 0.5) "
        'ON CONFLICT (rule_key, photo_key, evidence, face_key) DO NOTHING'),
    ),
    (
        'ix_exclusion_candidates_photo',
        'exclusion_candidates',
        'SELECT candidate_key FROM exclusion_candidates WHERE photo_key = ANY(%(keys)s)',
    ),
    (
        'ix_exclusion_audit_rule',
        'exclusion_audit',
        ('SELECT audit_key FROM exclusion_audit WHERE rule_key = %(rule)s '
        'ORDER BY run_at DESC, audit_key DESC LIMIT 1'),
    ),
    (
        'ix_event_details_range',
        'event_details',
        ('SELECT entity_key FROM event_details WHERE project_id = %(p)s '
        'ORDER BY start_local DESC, entity_key DESC LIMIT 50'),
    ),
    (
        'ix_memory_details_period',
        'memory_details',
        ('SELECT entity_key FROM memory_details WHERE project_id = %(p)s '
        'ORDER BY period_start DESC, entity_key DESC LIMIT 50'),
    ),
    (
        'ix_memory_member_details_photo',
        'memory_member_details',
        'SELECT entity_key FROM memory_member_details WHERE photo_key = ANY(%(keys)s)',
    ),
    (
        'pk_featured_log',
        'featured_log',
        ('SELECT photo_key FROM featured_log WHERE project_id = %(p)s '
        "AND featured_on >= DATE '2026-01-01' - 90"),
    ),
    (
        'ix_featured_log_photo',
        'featured_log',
        'SELECT featured_on FROM featured_log WHERE photo_key = ANY(%(keys)s)',
    ),
    (
        'pk_render_members',
        'render_members',
        'SELECT photo_key FROM render_members WHERE render_key = %(render)s',
    ),
    (
        'ix_render_members_photo',
        'render_members',
        'SELECT render_key FROM render_members WHERE photo_key = ANY(%(keys)s)',
    ),
    (
        'ix_calendar_events_start',
        'calendar_events',
        ('SELECT calendar_event_key FROM calendar_events WHERE project_id = %(p)s '
        "AND start_at >= TIMESTAMPTZ '2025-03-01' AND start_at < TIMESTAMPTZ '2025-03-08' "
        'ORDER BY start_at'),
    ),
    (
        'ix_calendar_events_date',
        'calendar_events',
        ('SELECT calendar_event_key FROM calendar_events WHERE project_id = %(p)s '
        "AND start_date >= DATE '2025-03-01' AND start_date < DATE '2025-03-08'"),
    ),
    (
        'ix_calendar_events_recurring',
        'calendar_events',
        # master_ids: the recurring entries of one calendar, when the window of its occurrences widens
        ('SELECT external_id FROM calendar_events WHERE project_id = %(p)s '
        'AND source_key = %(source)s AND recurrence IS NOT NULL ORDER BY calendar_event_key'),
    ),
    (
        'ix_calendar_events_start',
        'calendar_events',
        "SELECT e.calendar_event_key FROM calendar_events e JOIN calendar_sources s ON s.source_key = e.source_key WHERE e.project_id = %(p)s AND e.recurrence IS NULL AND s.enabled AND ((e.start_at >= TIMESTAMPTZ '2025-03-01' AND e.start_at < TIMESTAMPTZ '2025-03-08') OR (e.start_date >= DATE '2025-03-01' AND e.start_date <= DATE '2025-03-07')) ORDER BY coalesce(e.start_at, timezone('UTC', e.start_date::timestamp)), e.calendar_event_key LIMIT 101",
    ),
    (
        'ix_calendar_events_date',
        'calendar_events',
        "SELECT e.calendar_event_key FROM calendar_events e JOIN calendar_sources s ON s.source_key = e.source_key WHERE e.project_id = %(p)s AND e.recurrence IS NULL AND s.enabled AND ((e.start_at >= TIMESTAMPTZ '2025-03-01' AND e.start_at < TIMESTAMPTZ '2025-03-08') OR (e.start_date >= DATE '2025-03-01' AND e.start_date <= DATE '2025-03-07')) ORDER BY coalesce(e.start_at, timezone('UTC', e.start_date::timestamp)), e.calendar_event_key LIMIT 101",
    ),
    (
        'ix_calendar_events_instances',
        'calendar_events',
        # delete_events and delete_instances_not_in: the occurrences of a recurring entry
        ("DELETE FROM calendar_events WHERE project_id = %(p)s AND source_key = %(source)s "
        "AND recurring_event_id = 'r-5' AND external_id <> ALL(ARRAY['e-1', 'e-2'])"),
    ),
    (
        'uq_calendar_accounts_google_identity',
        'calendar_accounts',
        # the sign-in's INSERT ... ON CONFLICT arbiter
        ('SELECT account_key FROM calendar_accounts WHERE project_id = %(p)s '
        "AND provider = 'google' AND provider_subject = 'sub-77'"),
    ),
    (
        'uq_calendar_accounts_google_identity',
        'calendar_accounts',
        # subject_is_held: the check before a revoke, for the system (no project predicate)
        ("SELECT account_key FROM calendar_accounts WHERE provider = 'google' "
        "AND provider_subject = 'sub-77' AND secret_ciphertext IS NOT NULL AND status <> 'disabled' "
        'AND account_key <> 5 LIMIT 1'),
    ),
    (
        'uq_calendar_accounts_google_identity',
        'calendar_accounts',
        # subject_is_held for a person: only the projects they own (``in_projects``)
        ("SELECT account_key FROM calendar_accounts WHERE provider = 'google' "
        "AND provider_subject = 'sub-77' AND secret_ciphertext IS NOT NULL AND status <> 'disabled' "
        'AND account_key <> 5 AND project_id = ANY(ARRAY[%(p)s::uuid]) LIMIT 1'),
    ),
    (
        'uq_calendar_events_source_external',
        'calendar_events',
        ('SELECT calendar_event_key FROM calendar_events WHERE source_key = %(source)s '
        "AND external_id = 'e-5'"),
    ),
    (
        'pk_calendar_accounts',
        'calendar_accounts',
        # account_is_active: the check a sync makes before each write, a share lock on one row
        ('SELECT account_key FROM calendar_accounts WHERE project_id = %(p)s AND account_key = %(account)s '
        "AND status = 'active' AND secret_ciphertext IS NOT NULL FOR SHARE"),
    ),
    (
        'uq_calendar_sources_account_external',
        'calendar_sources',
        "SELECT source_key FROM calendar_sources WHERE account_key = %(account)s AND external_id = 'c-5'",
    ),
    (
        'ix_renders_memory',
        'renders',
        # renders.of_memory: the newest renders of a memory with the encoder of their jobs
        ('SELECT r.render_id, r.preset, r.job_id, r.render_key, r.status, r.n_photos, r.output_key, '
        "r.file_deleted_at, r.duration_s, r.size_bytes, r.created_at, j.progress #>> '{counters,encoder}' AS encoder "
        'FROM renders r LEFT JOIN jobs j ON j.id = r.job_id WHERE r.project_id = %(p)s '
        'AND r.memory_entity_key = %(memory)s ORDER BY r.render_key DESC LIMIT 20'),
    ),
    (
        'ix_renders_file',
        'renders',
        # the render sweep's keyset walk (src/db/repos/renders.py): done renders that still have a file
        ("SELECT render_key FROM renders WHERE project_id = %(p)s AND status = 'done' "
        'AND file_deleted_at IS NULL AND render_key > %(after)s ORDER BY render_key LIMIT 100'),
    ),
    (
        'uq_renders_render_id',
        'renders',
        # renders.load: the job reads its render by the wire id
        ('SELECT render_key, memory_entity_key, timeline, preset, status FROM renders '
        "WHERE project_id = %(p)s AND render_id = '00000000-0000-7000-8000-000000000001'"),
    ),
    (
        'uq_renders_render_id',
        'renders',
        # renders.view: the render route reads one render by the wire id with the encoder of its job
        ('SELECT r.render_key, r.status, r.n_photos, r.output_key, r.file_deleted_at, r.duration_s, '
        "r.size_bytes, r.created_at, j.progress #>> '{counters,encoder}' AS encoder FROM renders r "
        'LEFT JOIN jobs j ON j.id = r.job_id WHERE r.project_id = %(p)s '
        "AND r.render_id = '00000000-0000-7000-8000-000000000001'"),
    ),
    (
        'pk_render_members',
        'render_members',
        # renders.member_keys: the members of a page of renders (the sweep and the file route)
        'SELECT render_key, photo_key FROM render_members WHERE render_key = ANY(%(keys)s)',
    ),
    (
        'pk_renders|ix_renders_file',
        'renders',
        # renders.mark_swept: the stale renders of a page. The filter is the partial index's own
        # predicate, so on a small table the planner reads that index (a skip scan on render_key);
        # on a large one the primary key. Either one is an index read; a seq scan is the failure.
        ("UPDATE renders SET status = 'stale', stale_at = now(), file_deleted_at = now() "
        "WHERE render_key = ANY(%(keys)s) AND status = 'done' AND file_deleted_at IS NULL "
        'RETURNING render_key'),
    ),
    (
        'uq_music_tracks_track_id',
        'music_tracks',
        # music_tracks.get and beats_key_of: one track by its wire id
        ('SELECT music_track_key, track_id, title, artist, mood, licence, licence_url, attribution, '
        'storage_key, duration_s, bpm, beats_key, analysed_at FROM music_tracks WHERE project_id = %(p)s '
        "AND track_id = '00000000-0000-7000-8000-000000000001'"),
    ),
    (
        'uq_music_tracks_track_id',
        'music_tracks',
        # music_tracks.add_missing: the starter files the library holds already (the project prefix)
        ('SELECT storage_key FROM music_tracks WHERE project_id = %(p)s '
        "AND storage_key = ANY(CAST(ARRAY['a', 'b', 'c'] AS text[]))"),
    ),
    (
        'uq_music_tracks_track_id',
        'music_tracks',
        # music_tracks.add_if_room: the count of the library's tracks, capped at MAX_TRACKS rows read
        # in index order
        ('SELECT count(*) FROM (SELECT 1 FROM music_tracks WHERE project_id = %(p)s '
        'ORDER BY track_id LIMIT 500) t'),
    ),
    (
        'pk_music_tracks',
        'music_tracks',
        # music_tracks.list_all: the library's tracks oldest first, at most the library's cap
        'SELECT music_track_key FROM music_tracks WHERE project_id = %(p)s ORDER BY music_track_key LIMIT 500',
    ),
    (
        'pk_music_tracks',
        'music_tracks',
        # music_tracks.delete
        'DELETE FROM music_tracks WHERE music_track_key = %(rule)s',
    ),
    (
        'uq_music_tracks_track_id',
        'music_tracks',
        # music_tracks.mark_analysis_attempted
        ('UPDATE music_tracks SET analysis_attempted_at = now() WHERE project_id = %(p)s '
        "AND track_id = '00000000-0000-7000-8000-000000000001'"),
    ),
    (
        'pk_event_meanings',
        'event_meanings',
        'SELECT meaning_entity_key, score FROM event_meanings WHERE entity_key = ANY(%(keys)s)',
    ),
    (
        'ix_event_meanings_meaning',
        'event_meanings',
        'SELECT entity_key FROM event_meanings WHERE meaning_entity_key = %(memory)s',
    ),
    (
        'ix_box_texts_vote',
        'box_texts',
        'SELECT box_key FROM box_texts WHERE project_id = %(p)s AND vote_id = %(vote)s',
    ),
    (
        'ix_box_texts_readings',
        'box_texts',
        "SELECT max(box_key) FROM box_texts WHERE project_id = %(p)s AND reader <> 'vote'",
    ),
    (
        'ix_membership_state_weight',
        'membership_state',
        ("SELECT subject_key FROM membership_state WHERE entity_key = %(memory)s AND subject_kind = 'photo' "
        'ORDER BY weight DESC, subject_key LIMIT 200'),
    ),
    (
        'ix_photo_signals_blur',
        'photo_signals',
        ('SELECT photo_key FROM photo_signals WHERE project_id = %(p)s AND sharpness IS NOT NULL '
        'AND sharpness < 0.02'),
    ),
    (
        'ix_claims_exclusion_rule',
        'claims',
        # the statement the undo of a rule delete runs, bound the way psycopg takes it
        LIVE_DECISION_PHOTOS_SQL.replace(':rule_id', '%(rule_id)s'),
    ),
)  # fmt: skip

# indexes that serve a cascade or erasure of a key and no query of a lane: the foreign-key rule's own
FOREIGN_KEY_ONLY = {
    'ix_event_details_parent_trip_key', 'ix_exclusion_candidates_face_key',
    'ix_calendar_events_person_entity_key', 'ix_calendar_matches_event_entity_key',
    'ix_renders_music_track_key', 'ix_renders_job_id', 'ix_near_dup_groups_auto_top_key',
    *(f'ix_{t}_project_id' for t in (
        'exclusion_audit', 'photo_exclusions', 'exclusion_candidates', 'memory_chapters',
        'memory_member_details', 'memory_timelines', 'render_members', 'meaning_details',
        'event_meanings',
    )),
}  # fmt: skip


def _load(conn: Any, project: uuid.UUID, base: int, det: int) -> None:
    """``ROWS`` rows of every table the cases read, for ``project``; keys start above ``base``."""
    p = {'p': project, 'base': base, 'n': ROWS, 'det': det, 'rules': RULES}
    for sql in (
        # a decision per photo; rule keys 1..RULES of this project's block
        (
            'INSERT INTO photo_exclusions SELECT %(base)s + g, %(p)s, %(base)s / 1000 + 1 + mod(g, %(rules)s), '
            "CASE WHEN mod(g, 3) = 0 THEN 'forced' ELSE 'released' END FROM generate_series(1, %(n)s) g"
        ),
        (
            'INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, face_key, evidence, score) '
            "SELECT %(p)s, %(base)s / 1000 + 1 + mod(g, %(rules)s), %(base)s + g, %(base)s + g, 'face', "
            'mod(g * 7919, 10007) / 10007.0 FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO exclusion_audit (project_id, rule_key, run_at, n_photos_excluded, n_candidates, '
            'n_reviewed, n_pending_faces, thresholds, sweep_state) SELECT %(p)s, %(base)s / 1000 + 1 + mod(g, %(rules)s), '
            "now() - g * interval '1 minute', 1, 1, 1, 0, '{}', 'done' FROM generate_series(1, %(n)s) g"
        ),
        (
            'INSERT INTO event_details (entity_key, project_id, start_local, end_local, photo_count, '
            'away_from_home, segmenter_version, analyser_id) SELECT %(base)s + g, %(p)s, '
            "TIMESTAMP '2019-01-01' + g * interval '1 hour', TIMESTAMP '2019-01-01' + g * interval '1 hour', "
            "3, false, 'v1', %(det)s FROM generate_series(1, %(n)s) g"
        ),
        (
            'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
            "title_source, reasons, generator_version, analyser_id) SELECT %(base)s + g, %(p)s, 'event', "
            "DATE '2019-01-01' + g, DATE '2019-01-01' + g, 1, 'template', '[]', 'v1', %(det)s "
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, position, '
            "role, reasons) SELECT %(base)s + (g / 10), %(p)s, %(base)s + g, 0, mod(g, 10), 'member', '[]' "
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            "INSERT INTO featured_log SELECT %(p)s, DATE '2025-01-01' + (g / 20), %(base)s + g "
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            # three renders in four had their file swept
            'INSERT INTO renders (project_id, memory_entity_key, timeline, preset, n_photos, status, file_deleted_at) '
            "SELECT %(p)s, %(base)s + (g / 5), '{}', 'landscape_1080p', 5, 'done', "
            'CASE WHEN mod(g, 4) <> 0 THEN now() END FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO render_members SELECT %(base)s / 1000 + 1 + (g / 10), %(base)s + g, %(p)s '
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            # far more tracks than a library may hold (500), so the plan is the harder case
            'INSERT INTO music_tracks (project_id, title, artist, licence, licence_url, storage_key, '
            "duration_s) SELECT %(p)s, 't' || g, 'a', 'cc0', 'u', %(base)s || '-' || g, 100 "
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
            "SELECT %(p)s, 'ics_file', 'a' || g, 'active' FROM generate_series(1, 20) g"
        ),
        (
            'INSERT INTO calendar_accounts (project_id, provider, display_name, provider_subject, status) '
            "SELECT %(p)s, 'google', 'g-' || g, 'sub-' || g, 'active' FROM generate_series(1, 5000) g"
        ),
        (
            'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone) '
            'SELECT %(p)s, (SELECT min(account_key) FROM calendar_accounts WHERE project_id = %(p)s) + mod(g, 20), '
            "'c-' || g, 't', 'UTC' FROM generate_series(1, 2000) g"
        ),
        (
            'INSERT INTO calendar_events (project_id, source_key, external_id, summary, start_at, start_date, '
            'time_zone, event_type, status, visibility, updated_at, recurrence, recurring_event_id) SELECT %(p)s, '
            '(SELECT min(source_key) FROM calendar_sources WHERE project_id = %(p)s) + mod(g, 2000), '
            "'e-' || g, 's', CASE WHEN mod(g, 5) <> 0 THEN TIMESTAMPTZ '2020-01-01' + g * interval '30 minutes' END, "
            "CASE WHEN mod(g, 5) = 0 THEN DATE '2020-01-01' + (g / 20) END, 'UTC', 'default', 'confirmed', "
            "'default', now(), CASE WHEN mod(g, 1000) = 0 THEN ARRAY['RRULE:FREQ=YEARLY'] END, "
            "CASE WHEN mod(g, 500) = 1 THEN 'r-' || (g / 500) END "
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO event_meanings SELECT %(base)s + g, %(base)s + 1 + mod(g, 50), %(p)s, 0.5, NULL, %(det)s '
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, vote_id) '
            "SELECT %(base)s + g, %(p)s, 'vote', %(det)s, CASE WHEN mod(g, 50) = 0 THEN "
            'md5((%(base)s + (g / 50))::text)::uuid END FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, weight) '
            "SELECT %(base)s + 1 + mod(g, 20), %(p)s, 'photo', %(base)s + g, 'machine', mod(g * 7919, 10007) / 10007.0 "
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            # a decision per photo naming one of 20 rules
            'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload) '
            "SELECT %(p)s, 'human', 'human', CASE WHEN mod(g, 3) = 0 THEN 'exclusion_forced' "
            "ELSE 'exclusion_released' END, 'photo', %(base)s + g, "
            "jsonb_build_object('rule_id', 'rule-' || mod(g, %(rules)s)) FROM generate_series(1, %(n)s) g"
        ),
        (
            'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness) '
            'SELECT %(base)s + g, %(p)s, %(det)s, mod(g * 7919, 10007) / 10007.0 FROM generate_series(1, %(n)s) g'
        ),
    ):
        conn.execute(sql, p)


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        det = analyser(conn)
        project = make_project(conn, f'adv-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'adv-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        _load(conn, project, 0, det)
        _load(conn, other, 1_000_000, det)
        conn.execute('RESET session_replication_role')
        analyse(conn, *sorted({c[1] for c in CASES}))
        source, account, vote = (
            _scalar(conn, q, project)
            for q in (
                'SELECT min(source_key) FROM calendar_sources WHERE project_id = %s',
                'SELECT min(account_key) FROM calendar_accounts WHERE project_id = %s',
                'SELECT vote_id FROM box_texts WHERE project_id = %s AND vote_id IS NOT NULL LIMIT 1',
            )
        )
        yield (
            conn,
            {
                'p': project, 'rule': 3, 'photo': 22, 'keys': KEY_LIST, 'render': 2, 'after': 10, 'memory': 5, 'source': source,
                'account': account, 'vote': vote, 'rule_id': 'rule-3',
            },
        )  # fmt: skip


def _scalar(conn: Any, query: str, project: uuid.UUID) -> Any:
    row = conn.execute(query, (project,)).fetchone()
    assert row is not None
    return row[0]


@pytest.mark.parametrize(('index', 'table', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_chapter_five_statement_uses_its_index_and_never_scans_its_table(
    planner, index: str, table: str, statement: str
) -> None:
    conn, params = planner
    # a statement that calls a definer function (its body reads the index for the bound project,
    # ``schema_0024/definer_reads.py``) is planned bound to ``p`` with the plan of the body
    check(
        conn,
        [Statement(statement, params)],
        params['p'] if 'public.op_' in statement else None,
        never_scanned=(table,),
        indexes=(index,),
    )


def test_every_index_of_the_revision_has_a_case_or_is_a_foreign_key_index() -> None:
    made = {indexes.index_name(s) for s in (*indexes.CONCURRENT_INDEXES, *indexes.INDEXES)}
    assert made == plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES
    queried = {c[0] for c in CASES}
    assert made - FOREIGN_KEY_ONLY <= queried, sorted(made - FOREIGN_KEY_ONLY - queried)
    assert made >= FOREIGN_KEY_ONLY
